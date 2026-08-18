"""Run the frozen ViT Grad-CAM pilot and formal extension."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageDraw
from tqdm import tqdm

from cross_model_comparison import (
    center_mass_fraction,
    deletion_benchmark,
    map_rank_correlation,
    reset_module_parameters,
    topk_iou,
)
from data import make_transforms
from models import build_vit_b16
from vit_diagnostics import bootstrap_ci
from vit_interpretability import spatial_metrics, vit_gradcam_map


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTCOME_ORDER = ("FN", "FP", "TP", "TN")
AGREEMENT_METHODS = (
    "vit_rollout",
    "vit_transformer_attribution",
    "vit_legrad",
    "vit_occlusion",
    "resnet_gradcam",
)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path) -> dict:
    with open(resolve_path(path), "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def vit_outcome(label: int, prediction: int) -> str:
    if int(label) == 1:
        return "TP" if int(prediction) == 1 else "FN"
    return "FP" if int(prediction) == 1 else "TN"


def select_balanced_pilot(
    cohort: pd.DataFrame,
    samples_per_outcome: int,
    seed: int,
) -> pd.DataFrame:
    """Select fixed ViT FN/FP/TP/TN cases without inspecting explanations."""
    required = {"id", "label", "vit_prediction"}
    missing = required.difference(cohort.columns)
    if missing:
        raise ValueError(f"Cohort is missing columns: {sorted(missing)}")
    selected = cohort.copy()
    selected["vit_outcome"] = [
        vit_outcome(label, prediction)
        for label, prediction in zip(
            selected["label"], selected["vit_prediction"], strict=True
        )
    ]
    groups = []
    for offset, outcome in enumerate(OUTCOME_ORDER):
        candidates = selected[selected["vit_outcome"] == outcome]
        if len(candidates) < int(samples_per_outcome):
            raise ValueError(
                f"Only {len(candidates)} {outcome} cases are available; "
                f"need {samples_per_outcome}"
            )
        groups.append(
            candidates.sample(
                n=int(samples_per_outcome), random_state=int(seed) + offset
            )
        )
    result = pd.concat(groups, ignore_index=True)
    result["vit_outcome"] = pd.Categorical(
        result["vit_outcome"], OUTCOME_ORDER, ordered=True
    )
    return result.sort_values(["vit_outcome", "id"]).reset_index(drop=True)


def load_vit(cfg: dict, device: torch.device) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(
        resolve_path(cfg["model"]["checkpoint"]),
        map_location="cpu",
        weights_only=False,
    )
    expected_epoch = int(cfg["model"]["expected_epoch"])
    if int(checkpoint.get("epoch", -1)) != expected_epoch:
        raise RuntimeError(
            f"ViT checkpoint epoch {checkpoint.get('epoch')} does not match {expected_epoch}"
        )
    model = build_vit_b16(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint


def verify_torchcam(cfg: dict) -> str:
    actual = importlib.metadata.version("torchcam")
    expected = str(cfg["torchcam"]["version"])
    if actual != expected:
        raise RuntimeError(f"Expected torchcam {expected}, found {actual}")
    return actual


def _sample_seed(base_seed: int, sample_id: str) -> int:
    return int(base_seed) + int(str(sample_id)[:8], 16)


def _overlay(image: Image.Image, values: np.ndarray) -> Image.Image:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import colormaps

    base = np.asarray(image.resize((224, 224)).convert("RGB"), dtype=np.float32)
    heat = Image.fromarray((np.asarray(values) * 255).astype(np.uint8)).resize(
        (224, 224), Image.Resampling.BILINEAR
    )
    colors = colormaps["jet"](np.asarray(heat, dtype=np.float32) / 255.0)[..., :3]
    return Image.fromarray((0.55 * base + 0.45 * colors * 255).astype(np.uint8))


def save_visualization(
    output_path: Path,
    image: Image.Image,
    values: np.ndarray,
    sample: pd.Series,
) -> None:
    original = image.resize((224, 224)).convert("RGB")
    overlay = _overlay(original, values)
    canvas = Image.new("RGB", (448, 254), "white")
    canvas.paste(original, (0, 30))
    canvas.paste(overlay, (224, 30))
    draw = ImageDraw.Draw(canvas)
    label = (
        f"{sample['vit_outcome']}  y={int(sample['label'])}  "
        f"vit_pred={int(sample['vit_prediction'])}"
    )
    draw.text((6, 7), label, fill="black")
    draw.text((330, 7), "ViT Grad-CAM", fill="black")
    canvas.save(output_path)


def save_group_grids(manifest: pd.DataFrame, visual_dir: Path) -> None:
    for outcome in OUTCOME_ORDER:
        group = manifest[manifest["vit_outcome"].astype(str) == outcome]
        panels = [Image.open(visual_dir / f"{sample_id}.png").convert("RGB") for sample_id in group["id"]]
        if not panels:
            continue
        columns = 3
        rows = int(np.ceil(len(panels) / columns))
        grid = Image.new("RGB", (448 * columns, 254 * rows), "white")
        for index, panel in enumerate(panels):
            grid.paste(panel, ((index % columns) * 448, (index // columns) * 254))
            panel.close()
        grid.save(visual_dir / f"pilot_{outcome.lower()}_grid.png")


def select_sanity_cases(cohort: pd.DataFrame, sample_count: int) -> pd.DataFrame:
    """Reuse the fixed one-case-per-stratum sanity cohort."""
    return (
        cohort.groupby("stratum", observed=True, sort=False)
        .head(1)
        .head(int(sample_count))
        .reset_index(drop=True)
    )


def run_sanity_checks(
    cfg: dict,
    cohort: pd.DataFrame,
    image_dir: Path,
    transform,
    vit: torch.nn.Module,
    map_dir: Path,
    output_dir: Path,
    device: torch.device,
) -> pd.DataFrame:
    """Check Grad-CAM equivariance and sensitivity to learned ViT parameters."""
    selected = select_sanity_cases(cohort, int(cfg["sanity"]["samples"]))
    rows = []

    def load_image(sample_id: str) -> torch.Tensor:
        with Image.open(image_dir / f"{sample_id}.tif") as opened:
            return transform(opened.convert("RGB")).unsqueeze(0).to(device)

    def baseline_map(sample_id: str) -> np.ndarray:
        with np.load(map_dir / f"{sample_id}.npz") as cached:
            return cached["vit_gradcam"].copy()

    def append_row(
        sample: pd.Series,
        check: str,
        baseline: np.ndarray,
        comparison: np.ndarray,
    ) -> None:
        baseline_constant = bool(float(np.ptp(baseline)) <= 1e-8)
        comparison_constant = bool(float(np.ptp(comparison)) <= 1e-8)
        correlation = float("nan")
        if not baseline_constant and not comparison_constant:
            correlation = map_rank_correlation(baseline, comparison)
        rows.append(
            {
                "id": str(sample["id"]),
                "stratum": str(sample["stratum"]),
                "check": check,
                "method": "vit_gradcam",
                "spearman": correlation,
                "baseline_constant": baseline_constant,
                "comparison_constant": comparison_constant,
            }
        )

    if bool(cfg["sanity"].get("horizontal_flip", True)):
        for _, sample in tqdm(
            selected.iterrows(), total=len(selected), desc="Grad-CAM flip sanity"
        ):
            sample_id = str(sample["id"])
            image = load_image(sample_id)
            flipped_map = vit_gradcam_map(
                vit,
                torch.flip(image, dims=[3]),
                target_label=int(sample["label"]),
            )[0]
            append_row(
                sample,
                "horizontal_flip_equivariance",
                baseline_map(sample_id),
                np.fliplr(flipped_map),
            )

    def append_randomization_rows(check: str, module: torch.nn.Module) -> None:
        state = {
            key: value.detach().cpu().clone()
            for key, value in module.state_dict().items()
        }
        try:
            reset_module_parameters(module)
            for _, sample in tqdm(
                selected.iterrows(), total=len(selected), desc=f"Grad-CAM {check}"
            ):
                sample_id = str(sample["id"])
                randomized_map = vit_gradcam_map(
                    vit,
                    load_image(sample_id),
                    target_label=int(sample["label"]),
                )[0]
                append_row(
                    sample,
                    check,
                    baseline_map(sample_id),
                    randomized_map,
                )
        finally:
            module.load_state_dict(state)

    if bool(cfg["sanity"].get("parameter_randomization", True)):
        append_randomization_rows(
            "last_block_randomization", vit.encoder.layers[-1]
        )
        append_randomization_rows("late_stage_randomization", vit.encoder.layers)

    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "sanity_metrics.csv", index=False)
    summary = (
        result.groupby(["check", "method"], as_index=False)
        .agg(
            n_total=("id", "size"),
            n_valid=("spearman", "count"),
            mean_spearman=("spearman", "mean"),
            median_spearman=("spearman", "median"),
            constant_comparisons=("comparison_constant", "sum"),
        )
        .sort_values("check")
    )
    summary.to_csv(output_dir / "sanity_summary.csv", index=False)
    (output_dir / "sanity_metadata.json").write_text(
        json.dumps(
            {
                "samples": int(len(selected)),
                "sample_ids": selected["id"].astype(str).tolist(),
                "checks": sorted(result["check"].unique().tolist()),
                "target": str(cfg["spatial"]["target"]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary


def compute_sample(
    cfg: dict,
    sample: pd.Series,
    image: torch.Tensor,
    vit: torch.nn.Module,
    existing_maps: dict[str, np.ndarray],
) -> dict[str, object]:
    target = int(sample["label"])
    with torch.no_grad():
        direct_before = float(vit(image).reshape(-1)[0].cpu())
    started = time.perf_counter()
    values, captured_logit, returned_target = vit_gradcam_map(
        vit, image, target_label=target
    )
    elapsed = time.perf_counter() - started
    with torch.no_grad():
        direct_after = float(vit(image).reshape(-1)[0].cpu())
    if returned_target != target:
        raise RuntimeError("ViT Grad-CAM returned the wrong target label")

    spatial_row = {
        "id": str(sample["id"]),
        "label": target,
        "vit_prediction": int(sample["vit_prediction"]),
        "vit_outcome": str(sample["vit_outcome"]),
        "stratum": str(sample["stratum"]),
        "comparison_group": str(sample["comparison_group"]),
        "finite": bool(np.isfinite(values).all()),
        "constant": bool(float(np.ptp(values)) <= 1e-8),
        "captured_logit": captured_logit,
        "direct_logit_before": direct_before,
        "direct_logit_after": direct_after,
        "max_logit_difference": float(
            max(abs(captured_logit - direct_before), abs(direct_after - direct_before))
        ),
        "runtime_seconds": float(elapsed),
        **spatial_metrics(values),
        "center_mass_fraction": center_mass_fraction(values),
    }

    agreement_rows = []
    for method in AGREEMENT_METHODS:
        if method not in existing_maps:
            raise KeyError(f"Existing map cache is missing {method}")
        agreement_rows.append(
            {
                "id": str(sample["id"]),
                "vit_outcome": str(sample["vit_outcome"]),
                "other_method": method,
                "spearman": map_rank_correlation(values, existing_maps[method]),
                "topk_iou": topk_iou(
                    values,
                    existing_maps[method],
                    float(cfg["spatial"]["topk_fraction"]),
                ),
            }
        )

    deletion_rows = deletion_benchmark(
        vit,
        image,
        {"gradcam": values},
        patch_size=int(cfg["spatial"]["patch_size"]),
        target_label=target,
        fractions=cfg["spatial"]["deletion_fractions"],
        seed=_sample_seed(int(cfg["seed"]), str(sample["id"])),
        blur_kernel=int(cfg["spatial"]["blur_kernel"]),
        batch_size=int(cfg["spatial"]["deletion_batch_size"]),
    )
    for row in deletion_rows:
        row.update(
            {
                "id": str(sample["id"]),
                "vit_outcome": str(sample["vit_outcome"]),
            }
        )
    return {
        "map": values,
        "spatial": spatial_row,
        "agreement": agreement_rows,
        "deletion": deletion_rows,
    }


def annotate_payload_quality(payload: dict[str, object]) -> dict[str, object]:
    """Mark metrics that are undefined when Grad-CAM has no spatial variation."""
    spatial = payload["spatial"]
    valid_for_ranking = bool(spatial["finite"] and not spatial["constant"])
    spatial["valid_for_ranking"] = valid_for_ranking

    for row in payload["agreement"]:
        row["valid_for_ranking"] = valid_for_ranking
        if not valid_for_ranking:
            row["spearman"] = float("nan")
            row["topk_iou"] = float("nan")

    for row in payload["deletion"]:
        row["valid_for_ranking"] = valid_for_ranking
        if row["method"] == "gradcam" and not valid_for_ranking:
            for metric in (
                "deletion_auc",
                "faithfulness_gain",
                "score_drop_at_0.1",
                "score_drop_at_0.25",
            ):
                row[metric] = float("nan")
    return payload


def write_tables(output_dir: Path, records: dict[str, list]) -> None:
    pd.DataFrame(records["spatial"]).to_csv(
        output_dir / "sample_metrics.csv", index=False
    )
    pd.DataFrame(records["agreement"]).to_csv(
        output_dir / "agreement_metrics.csv", index=False
    )
    deletion = pd.DataFrame(records["deletion"])
    if not deletion.empty:
        deletion["fractions"] = deletion["fractions"].map(json.dumps)
        deletion["scores"] = deletion["scores"].map(json.dumps)
    deletion.to_csv(output_dir / "deletion_metrics.csv", index=False)


def summarize(
    cfg: dict,
    mode: str,
    manifest: pd.DataFrame,
    records: dict[str, list],
    output_dir: Path,
) -> dict[str, object]:
    spatial = pd.DataFrame(records["spatial"])
    agreement = pd.DataFrame(records["agreement"])
    deletion = pd.DataFrame(records["deletion"])
    gradcam = deletion[
        (deletion["method"] == "gradcam") & deletion["valid_for_ranking"]
    ]
    gains = gradcam["faithfulness_gain"].dropna().to_numpy(dtype=np.float64)
    if len(gains) == 0:
        raise RuntimeError("No valid ViT Grad-CAM maps remain for faithfulness analysis")
    constant_ids = spatial.loc[spatial["constant"], "id"].astype(str).tolist()
    summary: dict[str, object] = {
        "mode": mode,
        "sample_count": int(len(spatial)),
        "expected_sample_count": int(len(manifest)),
        "outcome_counts": {
            str(key): int(value)
            for key, value in spatial["vit_outcome"].value_counts().items()
        },
        "finite_maps": int(spatial["finite"].sum()),
        "constant_maps": int(spatial["constant"].sum()),
        "constant_map_fraction": float(spatial["constant"].mean()),
        "constant_map_ids": constant_ids,
        "valid_maps_for_ranking": int(spatial["valid_for_ranking"].sum()),
        "valid_faithfulness_n": int(len(gains)),
        "maximum_logit_difference": float(spatial["max_logit_difference"].max()),
        "mean_runtime_seconds": float(spatial["runtime_seconds"].mean()),
        "mean_faithfulness_gain": float(gains.mean()),
        "positive_gain_fraction": float(np.mean(gains > 0)),
        "inferential": mode == "formal",
        "torchcam_version": str(cfg["torchcam"]["version"]),
        "torchcam_source_commit": str(cfg["torchcam"]["source_commit"]),
        "torchcam_source_archive_sha256": str(
            cfg["torchcam"]["source_archive_sha256"]
        ),
    }
    if mode == "formal":
        low, high = bootstrap_ci(
            gains,
            np.zeros(len(gains)),
            metric=lambda first, _second: float(np.mean(first)),
            repetitions=int(cfg["spatial"]["bootstrap_repetitions"]),
            seed=int(cfg["seed"]) + 2100,
        )
        summary["faithfulness_gain_ci95"] = [low, high]

    faithfulness_rows = []
    grouped_gains = [("overall", "all", gradcam)]
    grouped_gains.extend(
        ("vit_outcome", outcome, gradcam[gradcam["vit_outcome"] == outcome])
        for outcome in OUTCOME_ORDER
    )
    for index, (group_type, group, frame) in enumerate(grouped_gains):
        values = frame["faithfulness_gain"].dropna().to_numpy(dtype=np.float64)
        if len(values) == 0:
            continue
        ci_low = ci_high = float("nan")
        if mode == "formal":
            ci_low, ci_high = bootstrap_ci(
                values,
                np.zeros(len(values)),
                metric=lambda first, _second: float(np.mean(first)),
                repetitions=int(cfg["spatial"]["bootstrap_repetitions"]),
                seed=int(cfg["seed"]) + 2100 + index,
            )
        faithfulness_rows.append(
            {
                "group_type": group_type,
                "group": group,
                "n": int(len(values)),
                "mean_faithfulness_gain": float(values.mean()),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "positive_gain_fraction": float(np.mean(values > 0)),
                "inferential": mode == "formal",
            }
        )
    pd.DataFrame(faithfulness_rows).to_csv(
        output_dir / "faithfulness_summary.csv", index=False
    )

    valid_agreement = agreement[agreement["valid_for_ranking"]].copy()
    agreement_summary = (
        valid_agreement.groupby("other_method", as_index=False)
        .agg(
            n=("id", "count"),
            mean_spearman=("spearman", "mean"),
            mean_topk_iou=("topk_iou", "mean"),
        )
        .sort_values("mean_spearman", ascending=False)
    )
    agreement_summary.to_csv(output_dir / "agreement_summary.csv", index=False)

    max_difference = float(cfg["spatial"]["max_logit_difference"])
    summary["execution_pass"] = bool(
        len(spatial) == len(manifest)
        and spatial["finite"].all()
        and summary["maximum_logit_difference"] <= max_difference
    )
    summary["technical_pass"] = bool(
        summary["execution_pass"] and not spatial["constant"].any()
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=("pilot", "formal"), default="pilot")
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    torchcam_version = verify_torchcam(cfg)
    output_dir = resolve_path(cfg["output"]["dir"]) / args.mode
    map_dir = output_dir / "maps"
    record_dir = output_dir / "sample_records"
    visual_dir = output_dir / "visualizations"
    for directory in (output_dir, map_dir, record_dir, visual_dir):
        directory.mkdir(parents=True, exist_ok=True)

    cohort = pd.read_csv(resolve_path(cfg["cohort"]["manifest"]))
    if args.mode == "pilot":
        manifest = select_balanced_pilot(
            cohort,
            int(cfg["cohort"]["pilot_samples_per_outcome"]),
            int(cfg["seed"]),
        )
    else:
        manifest = cohort.copy()
        manifest["vit_outcome"] = [
            vit_outcome(label, prediction)
            for label, prediction in zip(
                manifest["label"], manifest["vit_prediction"], strict=True
            )
        ]
    manifest.to_csv(output_dir / "manifest.csv", index=False)

    device_setting = cfg.get("device", "auto")
    device = torch.device(
        "cuda" if device_setting == "auto" and torch.cuda.is_available() else device_setting
    )
    vit, checkpoint = load_vit(cfg, device)
    _, transform = make_transforms(int(cfg["data"]["image_size"]))
    image_dir = resolve_path(cfg["data"]["root"]) / "train"
    existing_map_dir = resolve_path(cfg["cohort"]["existing_maps"])
    records: dict[str, list] = {"spatial": [], "agreement": [], "deletion": []}

    for _, sample in tqdm(
        list(manifest.iterrows()), total=len(manifest), desc=f"ViT Grad-CAM {args.mode}"
    ):
        sample_id = str(sample["id"])
        map_path = map_dir / f"{sample_id}.npz"
        record_path = record_dir / f"{sample_id}.json"
        with Image.open(image_dir / f"{sample_id}.tif") as opened:
            pil_image = opened.convert("RGB")
            image = transform(pil_image).unsqueeze(0).to(device)
            if map_path.exists() and record_path.exists():
                with np.load(map_path) as cached:
                    values = cached["vit_gradcam"].copy()
                payload = json.loads(record_path.read_text(encoding="utf-8"))
            else:
                with np.load(existing_map_dir / f"{sample_id}.npz") as cached:
                    existing_maps = {key: cached[key].copy() for key in cached.files}
                payload = compute_sample(cfg, sample, image, vit, existing_maps)
                values = payload.pop("map")
                np.savez_compressed(map_path, vit_gradcam=values)
            payload = annotate_payload_quality(payload)
            record_path.write_text(
                json.dumps(payload, allow_nan=True), encoding="utf-8"
            )
            save_visualization(
                visual_dir / f"{sample_id}.png", pil_image, values, sample
            )
        for key in records:
            records[key].extend(
                [payload[key]] if key == "spatial" else payload[key]
            )
        write_tables(output_dir, records)

    if args.mode == "pilot":
        save_group_grids(manifest, visual_dir)
    sanity_summary = None
    if args.mode == "formal":
        sanity_summary = run_sanity_checks(
            cfg,
            manifest,
            image_dir,
            transform,
            vit,
            map_dir,
            output_dir,
            device,
        )
    summary = summarize(cfg, args.mode, manifest, records, output_dir)
    if sanity_summary is not None:
        summary["sanity_checks"] = json.loads(
            sanity_summary.to_json(orient="records")
        )
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
    status = "complete"
    if not summary["technical_pass"]:
        status = (
            "complete_with_limitations"
            if summary["execution_pass"]
            else "needs_review"
        )
    run_metadata = {
        "status": status,
        "mode": args.mode,
        "device": str(device),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "torchcam_version": torchcam_version,
        "summary": summary,
    }
    (output_dir / "run_status.json").write_text(
        json.dumps(run_metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(run_metadata, indent=2))


if __name__ == "__main__":
    main()
