"""Create a fixed-rule, case-level analysis of the ViT Grad-CAM extension."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from cross_model_comparison import (
    deletion_benchmark,
    map_rank_correlation,
    vit_rollout_map,
    vit_transformer_attribution_map,
)
from data import make_transforms
from run_vit_gradcam import load_config, load_vit, set_seed
from vit_diagnostics import bootstrap_ci
from vit_interpretability import legrad_map, patch_occlusion_map, vit_gradcam_map


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTCOME_ORDER = ("FN", "FP", "TP", "TN")
METHOD_ORDER = (
    "resnet_gradcam",
    "vit_rollout",
    "vit_transformer_attribution",
    "vit_legrad",
    "vit_gradcam",
    "vit_occlusion",
)
METHOD_LABELS = {
    "resnet_gradcam": "ResNet Grad-CAM",
    "vit_rollout": "ViT Rollout",
    "vit_transformer_attribution": "ViT TransAttr",
    "vit_legrad": "ViT LeGrad",
    "vit_gradcam": "ViT Grad-CAM",
    "vit_occlusion": "ViT Occlusion",
}
ROLE_LABELS = {
    "median": "median",
    "lower_decile": "lower 10%",
    "upper_decile": "upper 10%",
    "lowest_classaware_agreement": "lowest agreement",
}


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _valid_flag(values: pd.Series) -> pd.Series:
    return values.astype(str).str.lower().eq("true")


def build_analysis_frame(formal_dir: Path) -> pd.DataFrame:
    manifest = pd.read_csv(formal_dir / "manifest.csv")
    deletion = pd.read_csv(formal_dir / "deletion_metrics.csv")
    gradcam = deletion[deletion["method"] == "gradcam"].copy()
    gradcam = gradcam[_valid_flag(gradcam["valid_for_ranking"])]
    gradcam = gradcam[["id", "faithfulness_gain"]].rename(
        columns={"faithfulness_gain": "vit_gradcam_gain"}
    )

    agreement = pd.read_csv(formal_dir / "agreement_metrics.csv")
    agreement = agreement[_valid_flag(agreement["valid_for_ranking"])]
    agreement_wide = agreement.pivot(
        index="id", columns="other_method", values="spearman"
    ).reset_index()
    required = ["vit_legrad", "vit_transformer_attribution"]
    missing = [name for name in required if name not in agreement_wide]
    if missing:
        raise ValueError(f"Missing class-aware agreement columns: {missing}")
    agreement_wide["mean_classaware_spearman"] = agreement_wide[required].mean(
        axis=1
    )

    frame = manifest.merge(gradcam, on="id", how="inner", validate="one_to_one")
    frame = frame.merge(
        agreement_wide, on="id", how="inner", validate="one_to_one"
    )
    if set(frame["vit_outcome"].unique()) != set(OUTCOME_ORDER):
        raise ValueError("The valid Grad-CAM cohort does not contain all outcomes")
    return frame.sort_values("id").reset_index(drop=True)


def _closest_case(
    frame: pd.DataFrame,
    column: str,
    target: float,
    excluded: set[str] | None = None,
) -> pd.Series:
    excluded = excluded or set()
    candidates = frame[~frame["id"].astype(str).isin(excluded)].copy()
    if candidates.empty:
        raise ValueError("No candidate remains for the fixed selection rule")
    candidates["_distance"] = (candidates[column] - float(target)).abs()
    return candidates.sort_values(["_distance", "id"]).iloc[0]


def select_fixed_cases(frame: pd.DataFrame) -> pd.DataFrame:
    """Select median outcome cases plus a predeclared FP diagnostic spectrum."""
    rows: list[dict[str, object]] = []
    median_cases: dict[str, pd.Series] = {}
    for order, outcome in enumerate(OUTCOME_ORDER):
        group = frame[frame["vit_outcome"] == outcome]
        target = float(group["vit_gradcam_gain"].median())
        sample = _closest_case(group, "vit_gradcam_gain", target)
        median_cases[outcome] = sample
        rows.append(
            {
                "id": str(sample["id"]),
                "vit_outcome": outcome,
                "panel": "outcome_medians",
                "panel_order": order,
                "case_role": "median",
                "selection_rule": f"closest_to_{outcome.lower()}_median_gradcam_gain",
                "selection_target": target,
            }
        )

    fp = frame[frame["vit_outcome"] == "FP"]
    fp_median = median_cases["FP"]
    rows.append(
        {
            "id": str(fp_median["id"]),
            "vit_outcome": "FP",
            "panel": "fp_spectrum",
            "panel_order": 1,
            "case_role": "median",
            "selection_rule": "closest_to_fp_median_gradcam_gain",
            "selection_target": float(fp["vit_gradcam_gain"].median()),
        }
    )
    used = {str(fp_median["id"])}
    lower_target = float(fp["vit_gradcam_gain"].quantile(0.10))
    lower = _closest_case(fp, "vit_gradcam_gain", lower_target, used)
    used.add(str(lower["id"]))
    upper_target = float(fp["vit_gradcam_gain"].quantile(0.90))
    upper = _closest_case(fp, "vit_gradcam_gain", upper_target, used)
    used.add(str(upper["id"]))
    disagreement = (
        fp[~fp["id"].astype(str).isin(used)]
        .sort_values(["mean_classaware_spearman", "id"])
        .iloc[0]
    )
    for panel_order, role, sample, rule, target in (
        (
            0,
            "lower_decile",
            lower,
            "closest_to_fp_10th_percentile_gradcam_gain",
            lower_target,
        ),
        (
            2,
            "upper_decile",
            upper,
            "closest_to_fp_90th_percentile_gradcam_gain",
            upper_target,
        ),
        (
            3,
            "lowest_classaware_agreement",
            disagreement,
            "lowest_mean_spearman_with_legrad_and_transattr",
            float(disagreement["mean_classaware_spearman"]),
        ),
    ):
        rows.append(
            {
                "id": str(sample["id"]),
                "vit_outcome": "FP",
                "panel": "fp_spectrum",
                "panel_order": panel_order,
                "case_role": role,
                "selection_rule": rule,
                "selection_target": target,
            }
        )
    return pd.DataFrame(rows).sort_values(["panel", "panel_order"]).reset_index(
        drop=True
    )


def _method_key(frame: pd.DataFrame) -> pd.Series:
    return frame["model"].astype(str) + "_" + frame["method"].astype(str)


def build_case_metrics(
    selected: pd.DataFrame,
    analysis: pd.DataFrame,
    cross_model_dir: Path,
) -> pd.DataFrame:
    unique_ids = selected["id"].drop_duplicates()
    cases = analysis[analysis["id"].isin(unique_ids)].copy()
    old_deletion = pd.read_csv(cross_model_dir / "deletion_metrics.csv")
    old_deletion["method_key"] = _method_key(old_deletion)
    old_deletion = old_deletion[old_deletion["method_key"].isin(METHOD_ORDER)]
    gains = old_deletion.pivot(
        index="id", columns="method_key", values="faithfulness_gain"
    ).reset_index()
    gains = gains.rename(
        columns={name: f"{name}_gain" for name in METHOD_ORDER if name != "vit_gradcam"}
    )
    cases = cases.merge(gains, on="id", how="left", validate="one_to_one")
    ordered = [
        "id",
        "label",
        "vit_outcome",
        "stratum",
        "comparison_group",
        "resnet_prediction",
        "resnet_probability",
        "vit_prediction",
        "vit_probability",
        "vit_gradcam_gain",
        "resnet_gradcam_gain",
        "vit_rollout_gain",
        "vit_transformer_attribution_gain",
        "vit_legrad_gain",
        "vit_occlusion_gain",
        "mean_classaware_spearman",
        "vit_legrad",
        "vit_transformer_attribution",
        "vit_rollout",
        "vit_occlusion",
        "resnet_gradcam",
    ]
    return cases[ordered].sort_values(["vit_outcome", "id"]).reset_index(drop=True)


def build_method_outcome_summary(
    analysis: pd.DataFrame,
    formal_dir: Path,
    cross_model_dir: Path,
    repetitions: int,
    seed: int,
) -> pd.DataFrame:
    old = pd.read_csv(cross_model_dir / "deletion_metrics.csv")
    old["method_key"] = _method_key(old)
    old = old[old["method_key"].isin(METHOD_ORDER)].copy()
    old = old[["id", "method_key", "faithfulness_gain"]]

    new = pd.read_csv(formal_dir / "deletion_metrics.csv")
    new = new[
        (new["method"] == "gradcam") & _valid_flag(new["valid_for_ranking"])
    ][["id", "faithfulness_gain"]]
    new["method_key"] = "vit_gradcam"
    combined = pd.concat([old, new], ignore_index=True)
    combined = combined.merge(
        analysis[["id", "vit_outcome"]], on="id", how="inner", validate="many_to_one"
    )

    rows = []
    for method_index, method in enumerate(METHOD_ORDER):
        for outcome_index, outcome in enumerate(OUTCOME_ORDER):
            values = combined.loc[
                (combined["method_key"] == method)
                & (combined["vit_outcome"] == outcome),
                "faithfulness_gain",
            ].dropna().to_numpy(dtype=np.float64)
            low, high = bootstrap_ci(
                values,
                np.zeros(len(values)),
                metric=lambda first, _second: float(np.mean(first)),
                repetitions=int(repetitions),
                seed=int(seed) + method_index * 10 + outcome_index,
            )
            rows.append(
                {
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "vit_outcome": outcome,
                    "n": int(len(values)),
                    "mean_faithfulness_gain": float(values.mean()),
                    "ci_low": low,
                    "ci_high": high,
                    "positive_gain_fraction": float(np.mean(values > 0)),
                }
            )
    return pd.DataFrame(rows)


def _overlay(image: Image.Image, values: np.ndarray) -> np.ndarray:
    import matplotlib

    base = np.asarray(image.resize((224, 224)).convert("RGB"), dtype=np.float32) / 255
    heat = Image.fromarray((np.asarray(values) * 255).astype(np.uint8)).resize(
        (224, 224), Image.Resampling.BILINEAR
    )
    colors = matplotlib.colormaps["turbo"](
        np.asarray(heat, dtype=np.float32) / 255
    )[..., :3]
    return np.clip(0.58 * base + 0.42 * colors, 0, 1)


def render_case_grid(
    panel: pd.DataFrame,
    analysis: pd.DataFrame,
    image_dir: Path,
    cross_map_dir: Path,
    gradcam_map_dir: Path,
    output_path: Path,
    title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panel = panel.merge(analysis, on=["id", "vit_outcome"], validate="many_to_one")
    panel = panel.sort_values("panel_order")
    columns = ("original",) + METHOD_ORDER
    fig, axes = plt.subplots(
        len(panel), len(columns), figsize=(15.8, 2.45 * len(panel)), squeeze=False
    )
    for row_index, (_, sample) in enumerate(panel.iterrows()):
        sample_id = str(sample["id"])
        with Image.open(image_dir / f"{sample_id}.tif") as opened:
            image = opened.convert("RGB")
        with np.load(cross_map_dir / f"{sample_id}.npz") as cached:
            maps = {key: cached[key].copy() for key in cached.files}
        with np.load(gradcam_map_dir / f"{sample_id}.npz") as cached:
            maps["vit_gradcam"] = cached["vit_gradcam"].copy()
        for column_index, method in enumerate(columns):
            axis = axes[row_index, column_index]
            if method == "original":
                axis.imshow(image.resize((224, 224)))
            else:
                axis.imshow(_overlay(image, maps[method]))
            axis.set_axis_off()
            if row_index == 0:
                axis.set_title(
                    "Original" if method == "original" else METHOD_LABELS[method],
                    fontsize=9,
                    pad=5,
                )
        role = ROLE_LABELS.get(str(sample["case_role"]), str(sample["case_role"]))
        row_text = (
            f"{sample['vit_outcome']} | {role}\n"
            f"ViT p={float(sample['vit_probability']):.3f}\n"
            f"Grad-CAM gain={float(sample['vit_gradcam_gain']):+.3f}"
        )
        axes[row_index, 0].text(
            -0.08,
            0.5,
            row_text,
            transform=axes[row_index, 0].transAxes,
            ha="right",
            va="center",
            fontsize=8,
        )
    fig.suptitle(title, fontsize=13, y=0.995)
    fig.text(
        0.995,
        0.005,
        "All maps target the ground-truth class; warmer colors indicate higher attribution.",
        ha="right",
        fontsize=8,
    )
    fig.subplots_adjust(left=0.13, right=0.995, top=0.94, bottom=0.035, wspace=0.03, hspace=0.12)
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)


def fixed_error_selection(
    selection: pd.DataFrame, analysis: pd.DataFrame
) -> pd.DataFrame:
    fn = selection[
        (selection["panel"] == "outcome_medians")
        & (selection["vit_outcome"] == "FN")
    ]
    fp = selection[selection["panel"] == "fp_spectrum"]
    errors = pd.concat([fn, fp], ignore_index=True).drop_duplicates("id")
    errors = errors.merge(
        analysis,
        on=["id", "vit_outcome"],
        validate="one_to_one",
    )
    if not (errors["label"].astype(int) != errors["vit_prediction"].astype(int)).all():
        raise ValueError("Prediction-target diagnostics must contain only ViT errors")
    errors["error_order"] = np.arange(len(errors))
    return errors


def generate_predicted_target_diagnostics(
    cfg: dict,
    errors: pd.DataFrame,
    image_dir: Path,
    formal_dir: Path,
    cross_model_dir: Path,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Explain selected errors using the class the ViT actually predicted."""
    set_seed(int(cfg["seed"]))
    setting = cfg.get("device", "auto")
    device = torch.device(
        "cuda" if setting == "auto" and torch.cuda.is_available() else setting
    )
    model, checkpoint = load_vit(cfg, device)
    _, transform = make_transforms(int(cfg["data"]["image_size"]))
    map_dir = output_dir / "predicted_target_maps"
    map_dir.mkdir(parents=True, exist_ok=True)
    deletion_rows = []
    agreement_rows = []
    technical_rows = []
    map_methods = (
        "vit_rollout",
        "vit_transformer_attribution",
        "vit_legrad",
        "vit_gradcam",
        "vit_occlusion",
    )

    for _, sample in errors.sort_values("error_order").iterrows():
        sample_id = str(sample["id"])
        target = int(sample["vit_prediction"])
        with Image.open(image_dir / f"{sample_id}.tif") as opened:
            image = transform(opened.convert("RGB")).unsqueeze(0).to(device)
        rollout, rollout_logit = vit_rollout_map(model, image)
        transattr, transattr_logit = vit_transformer_attribution_map(
            model, image, target
        )
        legrad, legrad_logit, _ = legrad_map(model, image, target_label=target)
        gradcam, gradcam_logit, _ = vit_gradcam_map(
            model, image, target_label=target
        )
        occlusion, _, _, _ = patch_occlusion_map(
            model,
            image,
            patch_size=int(cfg["spatial"]["patch_size"]),
            batch_size=int(cfg["spatial"]["occlusion_batch_size"]),
            target_label=target,
            blur_kernel=int(cfg["spatial"]["blur_kernel"]),
        )
        maps = {
            "vit_rollout": rollout,
            "vit_transformer_attribution": transattr,
            "vit_legrad": legrad,
            "vit_gradcam": gradcam,
            "vit_occlusion": occlusion,
        }
        constants = {
            method: bool(float(np.ptp(values)) <= 1e-8)
            for method, values in maps.items()
        }
        if not all(np.isfinite(values).all() for values in maps.values()):
            raise RuntimeError(f"Non-finite prediction-target map for {sample_id}")
        logits = np.asarray(
            [rollout_logit, transattr_logit, legrad_logit, gradcam_logit],
            dtype=np.float64,
        )
        if int(logits.mean() >= 0) != target:
            raise RuntimeError(f"Saved ViT prediction mismatch for {sample_id}")
        np.savez_compressed(map_dir / f"{sample_id}.npz", **maps)

        with np.load(cross_model_dir / "maps" / f"{sample_id}.npz") as cached:
            ground_truth_maps = {key: cached[key].copy() for key in cached.files}
        with np.load(formal_dir / "maps" / f"{sample_id}.npz") as cached:
            ground_truth_maps["vit_gradcam"] = cached["vit_gradcam"].copy()
        for method in map_methods:
            ground_truth_constant = bool(
                float(np.ptp(ground_truth_maps[method])) <= 1e-8
            )
            correlation = float("nan")
            if not constants[method] and not ground_truth_constant:
                correlation = map_rank_correlation(
                    ground_truth_maps[method], maps[method]
                )
            agreement_rows.append(
                {
                    "id": sample_id,
                    "vit_outcome": str(sample["vit_outcome"]),
                    "method": method,
                    "ground_truth_target": int(sample["label"]),
                    "prediction_target": target,
                    "target_switch_spearman": correlation,
                    "ground_truth_map_constant": ground_truth_constant,
                    "prediction_map_constant": constants[method],
                }
            )

        rows = deletion_benchmark(
            model,
            image,
            maps,
            patch_size=int(cfg["spatial"]["patch_size"]),
            target_label=target,
            fractions=cfg["spatial"]["deletion_fractions"],
            seed=int(cfg["seed"]) + 9000 + int(sample_id[:8], 16),
            blur_kernel=int(cfg["spatial"]["blur_kernel"]),
            batch_size=int(cfg["spatial"]["deletion_batch_size"]),
        )
        for row in rows:
            method = str(row["method"])
            valid = not constants.get(method, False)
            row.update(
                {
                    "id": sample_id,
                    "vit_outcome": str(sample["vit_outcome"]),
                    "ground_truth_target": int(sample["label"]),
                    "prediction_target": target,
                    "valid_for_ranking": valid,
                }
            )
            if method in maps and not valid:
                for metric in (
                    "deletion_auc",
                    "faithfulness_gain",
                    "score_drop_at_0.1",
                    "score_drop_at_0.25",
                ):
                    row[metric] = float("nan")
            deletion_rows.append(row)
        technical_rows.append(
            {
                "id": sample_id,
                "vit_outcome": str(sample["vit_outcome"]),
                "ground_truth_target": int(sample["label"]),
                "prediction_target": target,
                "vit_probability": float(sample["vit_probability"]),
                "maximum_method_logit_difference": float(np.ptp(logits)),
                **{f"{method}_constant": value for method, value in constants.items()},
            }
        )

    deletion = pd.DataFrame(deletion_rows)
    deletion["fractions"] = deletion["fractions"].map(json.dumps)
    deletion["scores"] = deletion["scores"].map(json.dumps)
    deletion.to_csv(output_dir / "predicted_target_deletion_metrics.csv", index=False)
    agreement = pd.DataFrame(agreement_rows)
    agreement.to_csv(output_dir / "target_switch_agreement.csv", index=False)
    technical = pd.DataFrame(technical_rows)
    technical.to_csv(output_dir / "predicted_target_case_metrics.csv", index=False)
    (output_dir / "predicted_target_metadata.json").write_text(
        json.dumps(
            {
                "sample_count": int(len(errors)),
                "sample_ids": errors["id"].astype(str).tolist(),
                "checkpoint_epoch": int(checkpoint["epoch"]),
                "target": "vit_prediction",
                "inferential": False,
                "purpose": "case-level error diagnosis only",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return deletion, agreement


def render_predicted_target_grid(
    errors: pd.DataFrame,
    image_dir: Path,
    predicted_map_dir: Path,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = (
        "original",
        "vit_rollout",
        "vit_transformer_attribution",
        "vit_legrad",
        "vit_gradcam",
        "vit_occlusion",
    )
    fig, axes = plt.subplots(
        len(errors), len(columns), figsize=(13.7, 2.4 * len(errors)), squeeze=False
    )
    for row_index, (_, sample) in enumerate(
        errors.sort_values("error_order").iterrows()
    ):
        sample_id = str(sample["id"])
        with Image.open(image_dir / f"{sample_id}.tif") as opened:
            image = opened.convert("RGB")
        with np.load(predicted_map_dir / f"{sample_id}.npz") as cached:
            maps = {key: cached[key].copy() for key in cached.files}
        for column_index, method in enumerate(columns):
            axis = axes[row_index, column_index]
            axis.imshow(
                image.resize((224, 224))
                if method == "original"
                else _overlay(image, maps[method])
            )
            axis.set_axis_off()
            if row_index == 0:
                axis.set_title(
                    "Original" if method == "original" else METHOD_LABELS[method],
                    fontsize=9,
                    pad=5,
                )
        axes[row_index, 0].text(
            -0.08,
            0.5,
            (
                f"{sample['vit_outcome']} | "
                f"{ROLE_LABELS.get(str(sample['case_role']), str(sample['case_role']))}\n"
                f"y={int(sample['label'])}, pred={int(sample['vit_prediction'])}\n"
                f"ViT p={float(sample['vit_probability']):.3f}"
            ),
            transform=axes[row_index, 0].transAxes,
            ha="right",
            va="center",
            fontsize=8,
        )
    fig.suptitle(
        "Selected ViT Errors Explained for the Model's Predicted Class",
        fontsize=13,
        y=0.995,
    )
    fig.text(
        0.995,
        0.005,
        "Rollout is target-independent; all other maps target the incorrect predicted class. Descriptive cases only.",
        ha="right",
        fontsize=8,
    )
    fig.subplots_adjust(
        left=0.14, right=0.995, top=0.95, bottom=0.03, wspace=0.03, hspace=0.12
    )
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_gradcam_distribution(
    analysis: pd.DataFrame, summary: pd.DataFrame, output_path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#D95F5F", "#D4A72C", "#258F86", "#4477AA"]
    values = [
        analysis.loc[analysis["vit_outcome"] == outcome, "vit_gradcam_gain"].to_numpy()
        for outcome in OUTCOME_ORDER
    ]
    fig, axis = plt.subplots(figsize=(8.4, 5.2))
    boxes = axis.boxplot(
        values, tick_labels=OUTCOME_ORDER, patch_artist=True, showfliers=False
    )
    for patch, color in zip(boxes["boxes"], colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.48)
    rng = np.random.default_rng(42)
    for position, (outcome, points, color) in enumerate(
        zip(OUTCOME_ORDER, values, colors, strict=True), start=1
    ):
        jitter = rng.uniform(-0.16, 0.16, len(points))
        axis.scatter(
            np.full(len(points), position) + jitter,
            points,
            s=12,
            alpha=0.42,
            color=color,
            edgecolors="none",
        )
        row = summary[
            (summary["method"] == "vit_gradcam")
            & (summary["vit_outcome"] == outcome)
        ].iloc[0]
        mean = float(row["mean_faithfulness_gain"])
        axis.errorbar(
            position,
            mean,
            yerr=[[mean - float(row["ci_low"])], [float(row["ci_high"]) - mean]],
            fmt="D",
            color="black",
            markersize=5,
            capsize=4,
            linewidth=1.4,
        )
    axis.axhline(0, color="#444444", linewidth=1, linestyle="--")
    axis.set_ylabel("Faithfulness gain over shared random deletion")
    axis.set_title("ViT Grad-CAM Faithfulness by Prediction Outcome")
    axis.grid(axis="y", color="#DDDDDD", linewidth=0.7)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_method_outcomes(summary: pd.DataFrame, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ("#4C78A8", "#9C755F", "#B279A2", "#59A14F", "#E15759", "#F2B134")
    markers = ("o", "s", "^", "D", "P", "X")
    base = np.arange(len(OUTCOME_ORDER), dtype=np.float64)
    offsets = np.linspace(-0.25, 0.25, len(METHOD_ORDER))
    fig, axis = plt.subplots(figsize=(10.5, 5.8))
    for method, color, marker, offset in zip(
        METHOD_ORDER, colors, markers, offsets, strict=True
    ):
        frame = (
            summary[summary["method"] == method]
            .set_index("vit_outcome")
            .loc[list(OUTCOME_ORDER)]
        )
        means = frame["mean_faithfulness_gain"].to_numpy(dtype=np.float64)
        lower = frame["ci_low"].to_numpy(dtype=np.float64)
        upper = frame["ci_high"].to_numpy(dtype=np.float64)
        axis.errorbar(
            base + offset,
            means,
            yerr=np.vstack((means - lower, upper - means)),
            fmt=marker,
            color=color,
            label=METHOD_LABELS[method],
            capsize=3,
            linewidth=1.2,
            markersize=5,
        )
    axis.axhline(0, color="#444444", linewidth=1, linestyle="--")
    axis.set_xticks(base, OUTCOME_ORDER)
    axis.set_ylabel("Mean faithfulness gain over method-matched random deletion")
    axis.set_title("Outcome-Level Faithfulness Across the Explanation Chain")
    axis.grid(axis="y", color="#DDDDDD", linewidth=0.7)
    axis.legend(ncol=3, fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--formal-dir", default="results/vit_gradcam/formal"
    )
    parser.add_argument(
        "--cross-model-dir", default="results/cross_model_comparison"
    )
    parser.add_argument(
        "--data-root", default="data/pcam"
    )
    parser.add_argument(
        "--output-dir", default="results/vit_gradcam/case_analysis"
    )
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gradcam-config", default="configs/vit_gradcam.yaml")
    args = parser.parse_args()

    formal_dir = resolve_path(args.formal_dir)
    cross_model_dir = resolve_path(args.cross_model_dir)
    image_dir = resolve_path(args.data_root) / "train"
    output_dir = resolve_path(args.output_dir)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    analysis = build_analysis_frame(formal_dir)
    selection = select_fixed_cases(analysis)
    selection.to_csv(output_dir / "selection_manifest.csv", index=False)
    case_metrics = build_case_metrics(selection, analysis, cross_model_dir)
    case_metrics.to_csv(output_dir / "case_metrics.csv", index=False)
    method_summary = build_method_outcome_summary(
        analysis,
        formal_dir,
        cross_model_dir,
        repetitions=int(args.bootstrap_repetitions),
        seed=int(args.seed) + 5000,
    )
    method_summary.to_csv(output_dir / "method_outcome_summary.csv", index=False)

    fp_values = analysis.loc[
        analysis["vit_outcome"] == "FP", "vit_gradcam_gain"
    ].to_numpy(dtype=np.float64)
    fp_summary = {
        "n": int(len(fp_values)),
        "mean": float(fp_values.mean()),
        "standard_deviation": float(fp_values.std(ddof=1)),
        "positive_fraction": float(np.mean(fp_values > 0)),
        "quantiles": {
            str(key): float(value)
            for key, value in zip(
                ("0.10", "0.25", "0.50", "0.75", "0.90"),
                np.quantile(fp_values, (0.10, 0.25, 0.50, 0.75, 0.90)),
                strict=True,
            )
        },
    }
    (output_dir / "fp_distribution_summary.json").write_text(
        json.dumps(fp_summary, indent=2), encoding="utf-8"
    )

    render_case_grid(
        selection[selection["panel"] == "outcome_medians"],
        analysis,
        image_dir,
        cross_model_dir / "maps",
        formal_dir / "maps",
        figure_dir / "outcome_median_cases.png",
        "Fixed Typical Cases: Closest to Each Outcome's Median ViT Grad-CAM Gain",
    )
    render_case_grid(
        selection[selection["panel"] == "fp_spectrum"],
        analysis,
        image_dir,
        cross_model_dir / "maps",
        formal_dir / "maps",
        figure_dir / "fp_diagnostic_spectrum.png",
        "False-Positive Diagnostic Spectrum Selected Without Viewing Heatmaps",
    )
    plot_gradcam_distribution(
        analysis, method_summary, figure_dir / "gradcam_gain_by_outcome.png"
    )
    plot_method_outcomes(
        method_summary, figure_dir / "method_gain_by_outcome.png"
    )

    errors = fixed_error_selection(selection, analysis)
    errors[
        [
            "id",
            "vit_outcome",
            "case_role",
            "selection_rule",
            "error_order",
            "label",
            "vit_prediction",
            "vit_probability",
        ]
    ].to_csv(output_dir / "predicted_target_selection_manifest.csv", index=False)
    predicted_deletion, _ = generate_predicted_target_diagnostics(
        load_config(args.gradcam_config),
        errors,
        image_dir,
        formal_dir,
        cross_model_dir,
        output_dir,
    )
    render_predicted_target_grid(
        errors,
        image_dir,
        output_dir / "predicted_target_maps",
        figure_dir / "predicted_target_error_cases.png",
    )

    run_summary = {
        "valid_formal_cases": int(len(analysis)),
        "selection_rows": int(len(selection)),
        "unique_selected_cases": int(selection["id"].nunique()),
        "outcome_median_cases": int(
            (selection["panel"] == "outcome_medians").sum()
        ),
        "fp_spectrum_cases": int((selection["panel"] == "fp_spectrum").sum()),
        "predicted_target_error_cases": int(len(errors)),
        "predicted_target_deletion_rows": int(len(predicted_deletion)),
        "predicted_target_inferential": False,
        "selection_uses_heatmap_visuals": False,
        "bootstrap_repetitions": int(args.bootstrap_repetitions),
        "seed": int(args.seed),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(run_summary, indent=2))


if __name__ == "__main__":
    main()
