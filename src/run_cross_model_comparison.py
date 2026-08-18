"""Run the frozen ResNet-50 versus ViT-B/16 interpretability comparison."""

from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageDraw
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from cross_model_comparison import (
    STRATUM_ORDER,
    center_mass_fraction,
    deletion_benchmark,
    image_hashes,
    map_rank_correlation,
    merge_checkpoint_predictions,
    reset_module_parameters,
    resnet_gradcam_map,
    resnet_head_input,
    select_cross_model_cohort,
    topk_iou,
    vit_rollout_map,
    vit_transformer_attribution_map,
)
from data import HistopathologyDataset, make_transforms
from models import build_resnet50, build_vit_b16
from run_vit_diagnostics import extract_embeddings, run_concept_validation
from vit_diagnostics import (
    binary_metrics,
    bootstrap_ci,
    fit_logistic_head,
    make_diagnostic_frames,
    optimal_balanced_threshold,
    paired_bootstrap_difference,
)
from vit_interpretability import (
    PROXY_CONCEPTS,
    legrad_map,
    patch_occlusion_map,
    spatial_metrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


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


def load_models(cfg: dict, device: torch.device):
    resnet_checkpoint = torch.load(
        resolve_path(cfg["models"]["resnet_checkpoint"]),
        map_location="cpu",
        weights_only=False,
    )
    vit_checkpoint = torch.load(
        resolve_path(cfg["models"]["vit_checkpoint"]),
        map_location="cpu",
        weights_only=False,
    )
    expected = (
        ("ResNet", resnet_checkpoint, int(cfg["models"]["expected_resnet_epoch"])),
        ("ViT", vit_checkpoint, int(cfg["models"]["expected_vit_epoch"])),
    )
    for name, checkpoint, epoch in expected:
        if int(checkpoint.get("epoch", -1)) != epoch:
            raise RuntimeError(
                f"{name} checkpoint epoch {checkpoint.get('epoch')} does not match frozen epoch {epoch}"
            )

    resnet = build_resnet50(pretrained=False)
    resnet.load_state_dict(resnet_checkpoint["model_state_dict"])
    resnet.to(device).eval()
    vit = build_vit_b16(pretrained=False)
    vit.load_state_dict(vit_checkpoint["model_state_dict"])
    vit.to(device).eval()
    return resnet, vit, resnet_checkpoint, vit_checkpoint


def build_and_save_cohort(cfg: dict, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    resnet_predictions = pd.read_csv(resolve_path(cfg["models"]["resnet_predictions"]))
    vit_predictions = pd.read_csv(resolve_path(cfg["models"]["vit_predictions"]))
    merged = merge_checkpoint_predictions(resnet_predictions, vit_predictions)
    merged.to_csv(output_dir / "prediction_matrix.csv", index=False)
    counts = (
        merged.groupby(["stratum", "comparison_group"], sort=False)
        .size()
        .rename("n")
        .reset_index()
    )
    counts["stratum"] = pd.Categorical(counts["stratum"], STRATUM_ORDER, ordered=True)
    counts = counts.sort_values("stratum")
    counts.to_csv(output_dir / "prediction_strata_counts.csv", index=False)
    cohort = select_cross_model_cohort(
        merged,
        correct_controls_per_label=int(cfg["cohort"]["correct_controls_per_label"]),
        seed=int(cfg["seed"]),
    )
    cohort.to_csv(output_dir / "spatial_cohort.csv", index=False)
    return merged, cohort


def run_duplicate_audit(
    cfg: dict,
    frames,
    image_dir: Path,
    output_dir: Path,
) -> dict[str, int]:
    hash_path = output_dir / "image_hash_manifest.csv"
    if hash_path.exists():
        hashes = pd.read_csv(hash_path)
    else:
        rows = []
        for split, frame in (
            ("train", frames.train),
            ("validation", frames.validation),
            ("holdout", frames.holdout),
        ):
            for sample_id in tqdm(frame["id"].astype(str), desc=f"hashes:{split}"):
                exact, perceptual = image_hashes(image_dir / f"{sample_id}.tif")
                rows.append(
                    {
                        "id": sample_id,
                        "split": split,
                        "sha256": exact,
                        "dhash": perceptual,
                    }
                )
        hashes = pd.DataFrame(rows)
        hashes.to_csv(hash_path, index=False)

    collisions = []
    for kind in ("sha256", "dhash"):
        grouped = hashes.groupby(kind).filter(lambda group: group["split"].nunique() > 1)
        if not grouped.empty:
            grouped = grouped.copy()
            grouped.insert(0, "hash_type", kind)
            collisions.append(grouped)
    collision_frame = (
        pd.concat(collisions, ignore_index=True)
        if collisions
        else pd.DataFrame(columns=["hash_type", *hashes.columns])
    )
    collision_frame.to_csv(output_dir / "cross_split_hash_collisions.csv", index=False)

    label_lookup = {
        (split, str(row.id)): int(row.label)
        for split, frame in (
            ("train", frames.train),
            ("validation", frames.validation),
            ("holdout", frames.holdout),
        )
        for row in frame[["id", "label"]].itertuples(index=False)
    }
    candidate_pairs = []
    image_cache: dict[str, np.ndarray] = {}
    dhash_candidates = collision_frame[collision_frame["hash_type"] == "dhash"]
    for dhash, group in dhash_candidates.groupby("dhash"):
        for left, right in itertools.combinations(group.itertuples(index=False), 2):
            if left.split == right.split:
                continue
            pair_arrays = []
            for sample_id in (left.id, right.id):
                if sample_id not in image_cache:
                    with Image.open(image_dir / f"{sample_id}.tif") as image:
                        image_cache[sample_id] = (
                            np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
                        )
                pair_arrays.append(image_cache[sample_id])
            left_array, right_array = pair_arrays
            mae = float(np.mean(np.abs(left_array - right_array)))
            rmse = float(np.sqrt(np.mean((left_array - right_array) ** 2)))
            left_std = float(left_array.std())
            right_std = float(right_array.std())
            correlation = (
                float(np.corrcoef(left_array.ravel(), right_array.ravel())[0, 1])
                if left_std > 0.0 and right_std > 0.0
                else np.nan
            )
            candidate_pairs.append(
                {
                    "dhash": dhash,
                    "left_id": left.id,
                    "left_split": left.split,
                    "left_label": label_lookup[(left.split, left.id)],
                    "right_id": right.id,
                    "right_split": right.split,
                    "right_label": label_lookup[(right.split, right.id)],
                    "pixel_mae": mae,
                    "pixel_rmse": rmse,
                    "pixel_correlation": correlation,
                }
            )
    pair_frame = pd.DataFrame(candidate_pairs)
    pair_frame.to_csv(output_dir / "dhash_candidate_pair_metrics.csv", index=False)
    finite_correlations = (
        pair_frame["pixel_correlation"].dropna()
        if not pair_frame.empty
        else pd.Series(dtype=float)
    )
    return {
        "audited_images": int(len(hashes)),
        "exact_collision_rows": int((collision_frame["hash_type"] == "sha256").sum()),
        "dhash_collision_rows": int((collision_frame["hash_type"] == "dhash").sum()),
        "dhash_cross_split_pairs": int(len(pair_frame)),
        "minimum_dhash_pair_mae": (
            float(pair_frame["pixel_mae"].min()) if not pair_frame.empty else None
        ),
        "maximum_dhash_pair_correlation": (
            float(finite_correlations.max()) if not finite_correlations.empty else None
        ),
    }


def _load_npz(path: Path, frame: pd.DataFrame) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        cache = {key: data[key].copy() for key in data.files}
    if cache.get("ids", np.asarray([])).astype(str).tolist() != frame["id"].astype(str).tolist():
        return None
    return cache


def extract_resnet_embeddings(
    model: torch.nn.Module,
    frame: pd.DataFrame,
    image_dir: Path,
    transform,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    output_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    cached = _load_npz(output_path, frame)
    if cached is not None:
        return cached, {
            "head_reconstruction_max_abs_diff": float(
                cached["head_reconstruction_max_abs_diff"][0]
            ),
            "full_forward_max_abs_diff": float(cached["full_forward_max_abs_diff"][0]),
        }
    dataset = HistopathologyDataset(frame, image_dir=image_dir, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=device.type == "cuda",
    )
    ids, labels, embeddings, logits = [], [], [], []
    reconstruction_diff = 0.0
    full_forward_diff = 0.0
    model.eval()
    with torch.no_grad():
        for batch_index, (images, y, batch_ids) in enumerate(
            tqdm(loader, desc=f"embeddings:{output_path.stem}")
        ):
            images = images.to(device, non_blocking=True)
            features, output = resnet_head_input(model, images)
            reconstructed = model.fc(features)
            reconstruction_diff = max(
                reconstruction_diff,
                float((output - reconstructed).abs().max().detach().cpu()),
            )
            if batch_index == 0:
                direct = model(images)
                full_forward_diff = float((direct - output).abs().max().detach().cpu())
            ids.extend(str(value) for value in batch_ids)
            labels.extend(y.numpy().astype(np.int64).tolist())
            embeddings.append(features.cpu().numpy().astype(np.float32))
            logits.append(output[:, 0].cpu().numpy().astype(np.float32))
    all_logits = np.concatenate(logits)
    result = {
        "ids": np.asarray(ids),
        "labels": np.asarray(labels, dtype=np.int64),
        "embeddings": np.concatenate(embeddings),
        "logits": all_logits,
        "probabilities": torch.sigmoid(torch.from_numpy(all_logits)).numpy(),
        "head_reconstruction_max_abs_diff": np.asarray([reconstruction_diff]),
        "full_forward_max_abs_diff": np.asarray([full_forward_diff]),
    }
    np.savez(output_path, **result)
    return result, {
        "head_reconstruction_max_abs_diff": reconstruction_diff,
        "full_forward_max_abs_diff": full_forward_diff,
    }


def prepare_embedding_caches(
    cfg: dict,
    frames,
    image_dir: Path,
    transform,
    device: torch.device,
    resnet: torch.nn.Module,
    vit: torch.nn.Module,
    output_dir: Path,
):
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(exist_ok=True)
    resnet_caches, checks = {}, {}
    for split, frame in (
        ("train", frames.train),
        ("validation", frames.validation),
        ("holdout", frames.holdout),
    ):
        resnet_caches[split], checks[f"resnet_{split}"] = extract_resnet_embeddings(
            resnet,
            frame,
            image_dir,
            transform,
            device,
            batch_size=int(cfg["representations"]["batch_size"]),
            num_workers=int(cfg["data"].get("num_workers", 0)),
            output_path=cache_dir / f"resnet_{split}_embeddings.npz",
        )

    vit_cache_dir = resolve_path(cfg["representations"]["vit_diagnostics_dir"]) / "cache"
    vit_caches = {}
    for split, frame in (
        ("train", frames.train),
        ("validation", frames.validation),
        ("holdout", frames.holdout),
    ):
        source = vit_cache_dir / f"{split}_embeddings.npz"
        vit_caches[split] = _load_npz(source, frame)
        if vit_caches[split] is None:
            vit_caches[split], checks[f"vit_{split}"] = extract_embeddings(
                vit,
                frame,
                image_dir,
                transform,
                device,
                batch_size=int(cfg["representations"]["batch_size"]),
                num_workers=int(cfg["data"].get("num_workers", 0)),
                output_path=cache_dir / f"vit_{split}_embeddings.npz",
            )
        else:
            checks[f"vit_{split}"] = {
                "head_reconstruction_max_abs_diff": float(
                    vit_caches[split]["head_reconstruction_max_abs_diff"][0]
                ),
                "full_forward_max_abs_diff": float(
                    vit_caches[split]["full_forward_max_abs_diff"][0]
                ),
            }
    return resnet_caches, vit_caches, checks


def _metric_function(metric: str):
    if metric == "auc":
        return lambda y, p: float(roc_auc_score(y, p))
    if metric == "ap":
        return lambda y, p: float(average_precision_score(y, p))
    if metric == "ece":
        return lambda y, p: float(binary_metrics(y, p, threshold=0.5)["ece"])
    raise ValueError(metric)


def run_performance_comparison(
    cfg: dict,
    resnet_caches: dict,
    vit_caches: dict,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    repetitions = int(cfg["representations"]["bootstrap_repetitions"])
    seed = int(cfg["seed"])
    rows, difference_rows = [], []
    for split_index, split in enumerate(("validation", "holdout")):
        labels = resnet_caches[split]["labels"]
        if not np.array_equal(labels, vit_caches[split]["labels"]):
            raise RuntimeError(f"Model caches disagree on {split} labels")
        for model_index, (name, cache) in enumerate(
            (("resnet", resnet_caches[split]), ("vit", vit_caches[split]))
        ):
            probabilities = cache["probabilities"]
            estimates = binary_metrics(labels, probabilities, threshold=0.5)
            for metric in ("auc", "ap", "ece"):
                low, high = bootstrap_ci(
                    labels,
                    probabilities,
                    metric=_metric_function(metric),
                    repetitions=repetitions,
                    seed=seed + split_index * 100 + model_index * 10,
                    strata=labels,
                )
                rows.append(
                    {
                        "split": split,
                        "model": name,
                        "metric": metric,
                        "estimate": estimates[metric],
                        "ci_low": low,
                        "ci_high": high,
                        "n": len(labels),
                    }
                )
            for metric in ("balanced_accuracy", "sensitivity", "specificity"):
                rows.append(
                    {
                        "split": split,
                        "model": name,
                        "metric": metric,
                        "estimate": estimates[metric],
                        "ci_low": float("nan"),
                        "ci_high": float("nan"),
                        "n": len(labels),
                    }
                )
        for metric_index, metric in enumerate(("auc", "ap")):
            estimate, low, high = paired_bootstrap_difference(
                labels,
                reference=vit_caches[split]["probabilities"],
                candidate=resnet_caches[split]["probabilities"],
                metric=_metric_function(metric),
                repetitions=repetitions,
                seed=seed + 500 + split_index * 10 + metric_index,
            )
            difference_rows.append(
                {
                    "split": split,
                    "contrast": "resnet_minus_vit",
                    "metric": metric,
                    "estimate": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "n": len(labels),
                }
            )
    metric_frame = pd.DataFrame(rows)
    difference_frame = pd.DataFrame(difference_rows)
    metric_frame.to_csv(output_dir / "performance_metrics.csv", index=False)
    difference_frame.to_csv(output_dir / "performance_paired_differences.csv", index=False)
    return metric_frame, difference_frame


def run_representation_heads(
    cfg: dict,
    resnet_caches: dict,
    vit_caches: dict,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    seed = int(cfg["seed"])
    settings = cfg["representations"]
    repetitions = int(settings["bootstrap_repetitions"])
    existing_vit = pd.read_csv(
        resolve_path(settings["vit_diagnostics_dir"]) / "head_predictions.csv"
    )
    existing_vit = existing_vit[
        (existing_vit["split"] == "holdout")
        & (existing_vit["model"].isin(["current_head", "logistic_regression"]))
    ]
    vit_by_model = {
        name: group.set_index("id")
        for name, group in existing_vit.groupby("model", sort=False)
    }

    fitted_path = output_dir / "resnet_logistic_holdout_predictions.csv"
    metadata_path = output_dir / "resnet_logistic_metadata.json"
    if fitted_path.exists() and metadata_path.exists():
        resnet_logistic_frame = pd.read_csv(fitted_path)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        fitted = fit_logistic_head(
            resnet_caches["train"]["embeddings"],
            resnet_caches["train"]["labels"],
            seed=seed,
            cv_folds=int(settings["linear_cv_folds"]),
            n_jobs=int(settings.get("n_jobs", 1)),
        )
        probabilities = fitted.estimator.predict_proba(
            resnet_caches["holdout"]["embeddings"]
        )[:, 1]
        threshold = optimal_balanced_threshold(
            resnet_caches["train"]["labels"], fitted.train_probabilities
        )
        resnet_logistic_frame = pd.DataFrame(
            {
                "id": resnet_caches["holdout"]["ids"].astype(str),
                "label": resnet_caches["holdout"]["labels"],
                "probability": probabilities,
            }
        )
        resnet_logistic_frame.to_csv(fitted_path, index=False)
        metadata = {**fitted.metadata, "threshold": float(threshold)}
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    holdout_ids = resnet_caches["holdout"]["ids"].astype(str)
    labels = resnet_caches["holdout"]["labels"]
    probabilities = {
        ("resnet", "checkpoint_head"): resnet_caches["holdout"]["probabilities"],
        ("resnet", "logistic_regression"): resnet_logistic_frame.set_index("id")
        .loc[holdout_ids, "probability"]
        .to_numpy(),
        ("vit", "checkpoint_head"): vit_by_model["current_head"]
        .loc[holdout_ids, "probability"]
        .to_numpy(),
        ("vit", "logistic_regression"): vit_by_model["logistic_regression"]
        .loc[holdout_ids, "probability"]
        .to_numpy(),
    }
    rows = []
    for offset, ((backbone, head), values) in enumerate(probabilities.items()):
        for metric in ("auc", "ap", "ece"):
            estimate = _metric_function(metric)(labels, values)
            low, high = bootstrap_ci(
                labels,
                values,
                metric=_metric_function(metric),
                repetitions=repetitions,
                seed=seed + 700 + offset * 10,
                strata=labels,
            )
            rows.append(
                {
                    "backbone": backbone,
                    "head": head,
                    "metric": metric,
                    "estimate": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "n": len(labels),
                }
            )
    differences = []
    for backbone_index, backbone in enumerate(("resnet", "vit")):
        for metric_index, metric in enumerate(("auc", "ap")):
            estimate, low, high = paired_bootstrap_difference(
                labels,
                reference=probabilities[(backbone, "checkpoint_head")],
                candidate=probabilities[(backbone, "logistic_regression")],
                metric=_metric_function(metric),
                repetitions=repetitions,
                seed=seed + 900 + backbone_index * 10 + metric_index,
            )
            differences.append(
                {
                    "contrast": f"{backbone}_logistic_minus_checkpoint",
                    "metric": metric,
                    "estimate": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "n": len(labels),
                }
            )
    for head_index, head in enumerate(("checkpoint_head", "logistic_regression")):
        for metric_index, metric in enumerate(("auc", "ap")):
            # Reuse the performance-comparison bootstrap stream for the unchanged
            # checkpoint-head contrast so that one estimand has one reported CI.
            comparison_seed = (
                seed + 510 + metric_index
                if head == "checkpoint_head"
                else seed + 950 + head_index * 10 + metric_index
            )
            estimate, low, high = paired_bootstrap_difference(
                labels,
                reference=probabilities[("vit", head)],
                candidate=probabilities[("resnet", head)],
                metric=_metric_function(metric),
                repetitions=repetitions,
                seed=comparison_seed,
            )
            differences.append(
                {
                    "contrast": f"resnet_{head}_minus_vit_{head}",
                    "metric": metric,
                    "estimate": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "n": len(labels),
                }
            )
    metric_frame = pd.DataFrame(rows)
    difference_frame = pd.DataFrame(differences)
    metric_frame.to_csv(output_dir / "representation_head_metrics.csv", index=False)
    difference_frame.to_csv(output_dir / "representation_head_differences.csv", index=False)
    return metric_frame, difference_frame


def run_resnet_concepts(
    cfg: dict,
    resnet_caches: dict,
    output_dir: Path,
) -> pd.DataFrame:
    concept_dir = output_dir / "resnet_concepts"
    concept_dir.mkdir(exist_ok=True)
    metric_path = concept_dir / "concept_validation_metrics.csv"
    if not metric_path.exists():
        diagnostics = resolve_path(cfg["representations"]["vit_diagnostics_dir"])
        train_scores = pd.read_csv(diagnostics / "cache" / "train_proxy_scores.csv")
        holdout_scores = pd.read_csv(diagnostics / "cache" / "holdout_proxy_scores.csv")
        concept_cfg = {
            "seed": int(cfg["seed"]),
            "concept_validation": cfg["concept_validation"],
        }
        run_concept_validation(
            concept_cfg,
            train_scores,
            holdout_scores,
            resnet_caches["train"],
            resnet_caches["holdout"],
            concept_dir,
        )
    resnet_metrics = pd.read_csv(metric_path)
    vit_metrics = pd.read_csv(
        resolve_path(cfg["representations"]["vit_diagnostics_dir"])
        / "concept_validation_metrics.csv"
    )
    keys = ["concept", "model", "band", "task_stratum", "metric"]
    comparison = resnet_metrics.merge(
        vit_metrics,
        on=keys,
        suffixes=("_resnet", "_vit"),
        validate="one_to_one",
    )
    comparison["estimate_difference_resnet_minus_vit"] = (
        comparison["estimate_resnet"] - comparison["estimate_vit"]
    )
    comparison.to_csv(output_dir / "concept_comparison.csv", index=False)
    return comparison


def _sample_seed(base_seed: int, sample_id: str) -> int:
    return int(base_seed) + int(str(sample_id)[:8], 16)


def _spatial_record(
    sample: pd.Series,
    model: str,
    method: str,
    values: np.ndarray,
) -> dict[str, object]:
    array = np.asarray(values, dtype=np.float64)
    finite = bool(np.isfinite(array).all())
    constant = bool(not finite or np.ptp(array) <= 1e-12)
    return {
        "id": str(sample["id"]),
        "label": int(sample["label"]),
        "stratum": str(sample["stratum"]),
        "comparison_group": str(sample["comparison_group"]),
        "model": model,
        "method": method,
        "finite": finite,
        "constant": constant,
        "valid_for_ranking": bool(finite and not constant),
        **spatial_metrics(values),
        "center_mass_fraction": center_mass_fraction(values),
    }


def compute_sample_spatial(
    cfg: dict,
    sample: pd.Series,
    image: torch.Tensor,
    resnet: torch.nn.Module,
    vit: torch.nn.Module,
) -> tuple[dict[str, np.ndarray], dict[str, list[dict[str, object]]]]:
    settings = cfg["spatial"]
    target = int(sample["label"])
    patch_size = int(settings["patch_size"])
    maps: dict[str, np.ndarray] = {}
    maps["resnet_gradcam"], _ = resnet_gradcam_map(resnet, image, target)
    maps["resnet_occlusion"], _, _, _ = patch_occlusion_map(
        resnet,
        image,
        patch_size=patch_size,
        batch_size=int(settings["occlusion_batch_size"]),
        target_label=target,
        blur_kernel=int(settings["blur_kernel"]),
    )
    maps["vit_rollout"], _ = vit_rollout_map(vit, image)
    maps["vit_transformer_attribution"], _ = vit_transformer_attribution_map(
        vit, image, target
    )
    maps["vit_legrad"], _, _ = legrad_map(vit, image, target_label=target)
    maps["vit_occlusion"], _, _, _ = patch_occlusion_map(
        vit,
        image,
        patch_size=patch_size,
        batch_size=int(settings["occlusion_batch_size"]),
        target_label=target,
        blur_kernel=int(settings["blur_kernel"]),
    )

    spatial_rows = []
    valid_for_ranking: dict[str, bool] = {}
    for key, values in maps.items():
        model, method = key.split("_", 1)
        row = _spatial_record(sample, model, method, values)
        spatial_rows.append(row)
        valid_for_ranking[key] = bool(row["valid_for_ranking"])

    agreement_pairs = (
        ("resnet_gradcam", "resnet_occlusion"),
        ("vit_rollout", "vit_occlusion"),
        ("vit_transformer_attribution", "vit_occlusion"),
        ("vit_legrad", "vit_occlusion"),
        ("resnet_gradcam", "vit_rollout"),
        ("resnet_gradcam", "vit_transformer_attribution"),
        ("resnet_gradcam", "vit_legrad"),
        ("resnet_occlusion", "vit_occlusion"),
    )
    agreement_rows = []
    for first, second in agreement_pairs:
        valid = bool(valid_for_ranking[first] and valid_for_ranking[second])
        agreement_rows.append(
            {
                "id": str(sample["id"]),
                "label": int(sample["label"]),
                "stratum": str(sample["stratum"]),
                "comparison_group": str(sample["comparison_group"]),
                "first": first,
                "second": second,
                "valid_for_ranking": valid,
                "spearman": map_rank_correlation(maps[first], maps[second]) if valid else float("nan"),
                "topk_iou": topk_iou(
                    maps[first], maps[second], float(settings["topk_fraction"])
                ) if valid else float("nan"),
            }
        )

    deletion_rows = []
    sample_seed = _sample_seed(int(cfg["seed"]), str(sample["id"]))
    model_maps = {
        "resnet": {
            "gradcam": maps["resnet_gradcam"],
            "occlusion": maps["resnet_occlusion"],
        },
        "vit": {
            "rollout": maps["vit_rollout"],
            "transformer_attribution": maps["vit_transformer_attribution"],
            "legrad": maps["vit_legrad"],
            "occlusion": maps["vit_occlusion"],
        },
    }
    for model_name, model in (("resnet", resnet), ("vit", vit)):
        rows = deletion_benchmark(
            model,
            image,
            model_maps[model_name],
            patch_size=patch_size,
            target_label=target,
            fractions=settings["deletion_fractions"],
            seed=sample_seed,
            blur_kernel=int(settings["blur_kernel"]),
            batch_size=int(settings["deletion_batch_size"]),
        )
        for row in rows:
            key = f"{model_name}_{row['method']}"
            valid = valid_for_ranking.get(key, True)
            row["valid_for_ranking"] = bool(valid)
            if not valid:
                for metric in (
                    "deletion_auc",
                    "faithfulness_gain",
                    "score_drop_at_0.1",
                    "score_drop_at_0.25",
                ):
                    row[metric] = float("nan")
            deletion_rows.append(
                {
                    "id": str(sample["id"]),
                    "label": int(sample["label"]),
                    "stratum": str(sample["stratum"]),
                    "comparison_group": str(sample["comparison_group"]),
                    "model": model_name,
                    **row,
                }
            )
    return maps, {
        "spatial": spatial_rows,
        "agreement": agreement_rows,
        "deletion": deletion_rows,
    }


def _write_spatial_tables(output_dir: Path, records: dict[str, list]) -> None:
    pd.DataFrame(records["spatial"]).to_csv(output_dir / "spatial_metrics.csv", index=False)
    pd.DataFrame(records["agreement"]).to_csv(output_dir / "map_agreement.csv", index=False)
    deletion = pd.DataFrame(records["deletion"])
    if not deletion.empty:
        deletion["fractions"] = deletion["fractions"].map(json.dumps)
        deletion["scores"] = deletion["scores"].map(json.dumps)
    deletion.to_csv(output_dir / "deletion_metrics.csv", index=False)


def run_spatial_comparison(
    cfg: dict,
    cohort: pd.DataFrame,
    image_dir: Path,
    transform,
    device: torch.device,
    resnet: torch.nn.Module,
    vit: torch.nn.Module,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    map_dir = output_dir / "maps"
    sample_dir = output_dir / "sample_metrics"
    map_dir.mkdir(exist_ok=True)
    sample_dir.mkdir(exist_ok=True)
    records: dict[str, list] = {"spatial": [], "agreement": [], "deletion": []}
    for index, sample in tqdm(
        list(cohort.iterrows()), total=len(cohort), desc="cross-model spatial"
    ):
        sample_id = str(sample["id"])
        map_path = map_dir / f"{sample_id}.npz"
        record_path = sample_dir / f"{sample_id}.json"
        if map_path.exists() and record_path.exists():
            payload = json.loads(record_path.read_text(encoding="utf-8"))
        else:
            with Image.open(image_dir / f"{sample_id}.tif") as opened:
                image = transform(opened.convert("RGB")).unsqueeze(0).to(device)
            maps, payload = compute_sample_spatial(cfg, sample, image, resnet, vit)
            np.savez_compressed(map_path, **maps)
            record_path.write_text(json.dumps(payload, allow_nan=True), encoding="utf-8")
        for key in records:
            records[key].extend(payload[key])
        if (index + 1) % 10 == 0:
            _write_spatial_tables(output_dir, records)
    _write_spatial_tables(output_dir, records)
    return {key: pd.DataFrame(value) for key, value in records.items()}


def summarize_spatial(
    cfg: dict,
    spatial_results: dict[str, pd.DataFrame],
    output_dir: Path,
) -> pd.DataFrame:
    deletion = spatial_results["deletion"].copy()
    if "valid_for_ranking" in deletion:
        deletion = deletion[deletion["valid_for_ranking"]].copy()
    repetitions = int(cfg["spatial"]["bootstrap_repetitions"])
    seed = int(cfg["seed"])
    rows = []
    grouped = list(
        deletion.groupby(["model", "method", "comparison_group"], sort=True)
    )
    grouped.extend(
        ((model, method, "all"), frame)
        for (model, method), frame in deletion.groupby(["model", "method"], sort=True)
    )
    for offset, ((model, method, group), frame) in enumerate(grouped):
        values = frame["faithfulness_gain"].dropna().to_numpy(dtype=np.float64)
        if not len(values):
            continue
        low, high = bootstrap_ci(
            values,
            np.zeros(len(values)),
            metric=lambda first, _second: float(np.mean(first)),
            repetitions=repetitions,
            seed=seed + 1100 + offset,
        )
        rows.append(
            {
                "model": model,
                "method": method,
                "comparison_group": group,
                "metric": "mean_faithfulness_gain",
                "estimate": float(values.mean()),
                "ci_low": low,
                "ci_high": high,
                "n": len(values),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "faithfulness_summary.csv", index=False)
    return summary


def run_sanity_checks(
    cfg: dict,
    cohort: pd.DataFrame,
    image_dir: Path,
    transform,
    device: torch.device,
    resnet: torch.nn.Module,
    vit: torch.nn.Module,
    output_dir: Path,
) -> pd.DataFrame:
    sanity_path = output_dir / "sanity_metrics.csv"
    metadata_path = output_dir / "sanity_metadata.json"
    sanity_version = 2
    if sanity_path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("version") == sanity_version:
            return pd.read_csv(sanity_path)
    if sanity_path.exists() and not bool(cfg["sanity"].get("parameter_randomization", True)):
        return pd.read_csv(sanity_path)
    sample_count = int(cfg["sanity"]["samples"])
    selected = (
        cohort.groupby("stratum", observed=True, sort=False)
        .head(1)
        .head(sample_count)
        .reset_index(drop=True)
    )
    rows = []
    if bool(cfg["sanity"].get("horizontal_flip", True)):
        for _, sample in tqdm(selected.iterrows(), total=len(selected), desc="flip sanity"):
            sample_id = str(sample["id"])
            with Image.open(image_dir / f"{sample_id}.tif") as opened:
                image = transform(opened.convert("RGB")).unsqueeze(0).to(device)
            with np.load(output_dir / "maps" / f"{sample_id}.npz") as cached:
                baseline = {key: cached[key].copy() for key in cached.files}
            flipped = torch.flip(image, dims=[3])
            transformed = {
                "resnet_gradcam": resnet_gradcam_map(
                    resnet, flipped, int(sample["label"])
                )[0],
                "vit_rollout": vit_rollout_map(vit, flipped)[0],
                "vit_transformer_attribution": vit_transformer_attribution_map(
                    vit, flipped, int(sample["label"])
                )[0],
                "vit_legrad": legrad_map(
                    vit, flipped, target_label=int(sample["label"])
                )[0],
            }
            for method, values in transformed.items():
                rows.append(
                    {
                        "id": sample_id,
                        "stratum": sample["stratum"],
                        "check": "horizontal_flip_equivariance",
                        "method": method,
                        "spearman": map_rank_correlation(
                            baseline[method], np.fliplr(values)
                        ),
                    }
                )

    def append_randomization_rows(
        check: str,
        resnet_module: torch.nn.Module,
        vit_module: torch.nn.Module,
    ) -> None:
        resnet_state = {
            key: value.detach().cpu().clone()
            for key, value in resnet_module.state_dict().items()
        }
        vit_state = {
            key: value.detach().cpu().clone()
            for key, value in vit_module.state_dict().items()
        }
        try:
            reset_module_parameters(resnet_module)
            reset_module_parameters(vit_module)
            for _, sample in tqdm(
                selected.iterrows(), total=len(selected), desc=f"{check} sanity"
            ):
                sample_id = str(sample["id"])
                with Image.open(image_dir / f"{sample_id}.tif") as opened:
                    image = transform(opened.convert("RGB")).unsqueeze(0).to(device)
                with np.load(output_dir / "maps" / f"{sample_id}.npz") as cached:
                    baseline = {key: cached[key].copy() for key in cached.files}
                randomized = {
                    "resnet_gradcam": resnet_gradcam_map(
                        resnet, image, int(sample["label"])
                    )[0],
                    "vit_rollout": vit_rollout_map(vit, image)[0],
                    "vit_transformer_attribution": vit_transformer_attribution_map(
                        vit, image, int(sample["label"])
                    )[0],
                    "vit_legrad": legrad_map(
                        vit, image, target_label=int(sample["label"])
                    )[0],
                }
                for method, values in randomized.items():
                    rows.append(
                        {
                            "id": sample_id,
                            "stratum": sample["stratum"],
                            "check": check,
                            "method": method,
                            "spearman": map_rank_correlation(baseline[method], values),
                        }
                    )
        finally:
            resnet_module.load_state_dict(resnet_state)
            vit_module.load_state_dict(vit_state)

    if bool(cfg["sanity"].get("parameter_randomization", True)):
        append_randomization_rows(
            "last_block_randomization", resnet.layer4[-1], vit.encoder.layers[-1]
        )
        append_randomization_rows(
            "late_stage_randomization", resnet.layer4, vit.encoder.layers
        )
    result = pd.DataFrame(rows)
    result.to_csv(sanity_path, index=False)
    metadata_path.write_text(
        json.dumps(
            {
                "version": sanity_version,
                "samples": int(len(selected)),
                "multihead_attention_qkv_reset": True,
                "checks": sorted(result["check"].unique().tolist()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return result


def _overlay(image: Image.Image, values: np.ndarray) -> Image.Image:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import colormaps

    base = np.asarray(image.resize((224, 224)).convert("RGB"), dtype=np.float32)
    heat = Image.fromarray((np.asarray(values) * 255).astype(np.uint8)).resize(
        (224, 224), Image.Resampling.BILINEAR
    )
    colors = colormaps["jet"](np.asarray(heat, dtype=np.float32) / 255.0)[..., :3] * 255
    return Image.fromarray((0.55 * base + 0.45 * colors).astype(np.uint8))


def save_visualizations(
    cfg: dict,
    cohort: pd.DataFrame,
    image_dir: Path,
    output_dir: Path,
) -> None:
    visual_dir = output_dir / "visualizations"
    visual_dir.mkdir(exist_ok=True)
    selected = cohort.groupby("stratum", observed=True, sort=False).head(
        int(cfg["cohort"]["visualization_per_stratum"])
    )
    methods = (
        "resnet_gradcam",
        "resnet_occlusion",
        "vit_rollout",
        "vit_transformer_attribution",
        "vit_legrad",
        "vit_occlusion",
    )
    for _, sample in selected.iterrows():
        sample_id = str(sample["id"])
        with Image.open(image_dir / f"{sample_id}.tif") as opened:
            original = opened.convert("RGB").resize((224, 224))
        with np.load(output_dir / "maps" / f"{sample_id}.npz") as cached:
            panels = [("original", original)]
            panels.extend((method, _overlay(original, cached[method])) for method in methods)
        label_height = 30
        canvas = Image.new("RGB", (224 * len(panels), 224 + label_height), "white")
        draw = ImageDraw.Draw(canvas)
        for index, (name, panel) in enumerate(panels):
            canvas.paste(panel, (224 * index, label_height))
            draw.text((224 * index + 4, 8), name, fill="black")
        canvas.save(visual_dir / f"{sample['stratum']}_{sample_id}.png")


def write_report(
    cfg: dict,
    output_dir: Path,
    checkpoints: tuple[dict, dict],
    cohort: pd.DataFrame,
    duplicate_summary: dict[str, int],
    performance: pd.DataFrame,
    performance_differences: pd.DataFrame,
    faithfulness: pd.DataFrame,
    concept_comparison: pd.DataFrame,
    head_metrics: pd.DataFrame,
    head_differences: pd.DataFrame,
    sanity: pd.DataFrame,
) -> None:
    resnet_checkpoint, vit_checkpoint = checkpoints

    def metric_value(frame, **filters):
        mask = np.ones(len(frame), dtype=bool)
        for column, value in filters.items():
            mask &= frame[column].astype(str).to_numpy() == str(value)
        values = frame.loc[mask, "estimate"]
        return float(values.iloc[0]) if len(values) else float("nan")

    holdout_resnet = metric_value(
        performance, split="holdout", model="resnet", metric="auc"
    )
    holdout_vit = metric_value(performance, split="holdout", model="vit", metric="auc")
    holdout_gap = metric_value(
        performance_differences,
        split="holdout",
        contrast="resnet_minus_vit",
        metric="auc",
    )
    overall_faithfulness = faithfulness[
        faithfulness["comparison_group"] == "all"
    ][["model", "method", "estimate", "ci_low", "ci_high", "n"]]
    spatial = pd.read_csv(output_dir / "spatial_metrics.csv")
    agreement = pd.read_csv(output_dir / "map_agreement.csv")
    constant_maps = spatial[
        np.isclose(spatial["max_activation"], spatial["mean_activation"], atol=1e-12)
    ]
    agreement_summary = (
        agreement.groupby(["first", "second"], as_index=False)
        .agg(
            spearman=("spearman", "mean"),
            topk_iou=("topk_iou", "mean"),
            valid_spearman_n=("spearman", "count"),
        )
    )
    moderate = concept_comparison[
        (concept_comparison["band"] == "moderate")
        & (concept_comparison["task_stratum"] == "all")
        & (concept_comparison["metric"] == "auc")
    ]
    sanity_summary = (
        sanity.groupby(["check", "method"], as_index=False)["spearman"].mean()
        if not sanity.empty
        else pd.DataFrame()
    )
    report = f"""# Cross-Model Failure-Driven Comparison

## Frozen Protocol

- ResNet checkpoint: epoch {resnet_checkpoint['epoch']}, validation AUC {resnet_checkpoint['best_auc']:.6f}
- ViT checkpoint: epoch {vit_checkpoint['epoch']}, validation AUC {vit_checkpoint['best_auc']:.6f}
- Spatial cohort: N_cohort={len(cohort)} images from eight predeclared prediction strata
- Target: shared ground-truth class; 16x16 common deletion grid
- Independence claim: image-ID level only; patient/slide sources are unavailable

## Performance Confirmation

- ResNet holdout AUC: {holdout_resnet:.6f}
- ViT holdout AUC: {holdout_vit:.6f}
- Paired ResNet-minus-ViT holdout AUC: {holdout_gap:+.6f}

## Duplicate Audit

- Images audited: {duplicate_summary['audited_images']}
- Cross-split exact-hash collision rows: {duplicate_summary['exact_collision_rows']}
- Cross-split dHash collision rows: {duplicate_summary['dhash_collision_rows']}
- Cross-split dHash candidate pairs: {duplicate_summary.get('dhash_cross_split_pairs', 0)}
- Minimum candidate-pair pixel MAE: {duplicate_summary.get('minimum_dhash_pair_mae')}
- Maximum candidate-pair pixel correlation: {duplicate_summary.get('maximum_dhash_pair_correlation')}

dHash is a coarse perceptual collision screen. Candidate pairs are therefore retained
for pixel-level review rather than counted as duplicates. This audit cannot establish
slide/patient independence because those source identifiers are unavailable.

## Attribution Faithfulness

```
{overall_faithfulness.to_string(index=False) if not overall_faithfulness.empty else 'No rows'}
```

Positive faithfulness gain means the attribution order suppresses the shared target
faster than the sample-specific random order. Here, AUC denotes the area under the
target-score deletion curve, not ROC AUC. Faithfulness summaries use only maps with
a defined spatial ranking; their displayed n values are method-specific valid-image
counts. The 95% intervals are image-level percentile bootstrap intervals and therefore
do not establish patient- or slide-level generalization. Occlusion is a perturbation
reference, not independent validation of itself.

## Spatial Agreement

```
{agreement_summary.to_string(index=False)}
```

- Constant zero maps: {len(constant_maps)}
- Undefined Spearman rows caused by constant maps: {int(agreement['spearman'].isna().sum())}

Constant maps are retained in the cohort audit but excluded from rank-based and
deletion-ranking summaries; undefined values are retained as missing rather than
replaced by zero.

## Concept Encoding

```
{moderate[['concept', 'model', 'estimate_resnet', 'estimate_vit', 'estimate_difference_resnet_minus_vit']].to_string(index=False) if not moderate.empty else 'No rows'}
```

Concepts are reproducible visual proxies, not pathologist-validated clinical concepts.
Final-layer TCAV signs are degenerate under a linear head, so this comparison reports
independent CAV/CAR encoding and head separability rather than overstating a
sample-varying final-layer TCAV result.

## Representation Heads

```
{head_metrics[head_metrics['metric'].isin(['auc', 'ece'])].to_string(index=False)}
```

```
{head_differences.to_string(index=False)}
```

## Sanity Checks

```
{sanity_summary.to_string(index=False) if not sanity_summary.empty else 'No rows'}
```

Low randomization correlation is desirable. The late-stage check resets ResNet
layer4 and all ViT encoder blocks; the last-block check is intentionally weaker.
High flip correlation after inverse alignment indicates geometric stability.
Neither test establishes clinical validity.

## Interpretation Rules

- A visually sharp map is accepted only when its deletion result beats random.
- Rollout near random while gradient/perturbation methods beat random supports an
  explanation-method limitation, not an absence of learned features.
- Disagreement strata are primary for explaining the performance gap; agreement
  strata isolate architecture-specific explanation behavior.
- Null and contradictory results are retained, and all claims remain PCam
  image-level claims.
"""
    (output_dir / "cross_model_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--phase",
        choices=("all", "audit", "representations", "spatial", "sanity", "report"),
        default="all",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional deterministic cohort prefix for smoke testing only.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    output_dir = resolve_path(cfg["output"]["dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    data_root = resolve_path(cfg["data"]["root"])
    image_dir = data_root / "train"
    device_setting = cfg.get("device", "auto")
    device = torch.device(
        "cuda" if device_setting == "auto" and torch.cuda.is_available() else device_setting
    )
    print(f"device: {device}")
    frames = make_diagnostic_frames(
        data_root,
        train_size=int(cfg["data"]["train_size"]),
        val_size=int(cfg["data"]["val_size"]),
        holdout_size=int(cfg["data"]["holdout_size"]),
        seed=int(cfg["seed"]),
        holdout_seed=int(cfg["data"]["holdout_seed"]),
    )
    for name, frame in (
        ("train", frames.train),
        ("validation", frames.validation),
        ("holdout", frames.holdout),
    ):
        frame.to_csv(output_dir / f"{name}_manifest.csv", index=False)
    merged, cohort = build_and_save_cohort(cfg, output_dir)
    if set(merged["id"].astype(str)) != set(frames.validation["id"].astype(str)):
        raise RuntimeError("Prediction matrix does not match the reproduced validation split")
    resnet, vit, resnet_checkpoint, vit_checkpoint = load_models(cfg, device)
    _, transform = make_transforms(int(cfg["data"]["image_size"]))

    duplicate_summary_path = output_dir / "duplicate_summary.json"
    if bool(cfg["duplicate_audit"].get("enabled", True)) and args.phase in {"all", "audit"}:
        duplicate_summary = run_duplicate_audit(cfg, frames, image_dir, output_dir)
        duplicate_summary_path.write_text(
            json.dumps(duplicate_summary, indent=2), encoding="utf-8"
        )
    elif duplicate_summary_path.exists():
        duplicate_summary = json.loads(duplicate_summary_path.read_text(encoding="utf-8"))
    else:
        duplicate_summary = {
            "audited_images": 0,
            "exact_collision_rows": 0,
            "dhash_collision_rows": 0,
        }
    if args.phase == "audit":
        print(json.dumps(duplicate_summary, indent=2))
        return

    if args.phase in {"all", "representations"}:
        resnet_caches, vit_caches, extraction_checks = prepare_embedding_caches(
            cfg, frames, image_dir, transform, device, resnet, vit, output_dir
        )
        max_difference = max(
            value["full_forward_max_abs_diff"] for value in extraction_checks.values()
        )
        if max_difference > float(cfg["representations"]["max_logit_difference"]):
            raise RuntimeError(f"Embedding path differs from full model by {max_difference}")
        performance, performance_differences = run_performance_comparison(
            cfg, resnet_caches, vit_caches, output_dir
        )
        head_metrics, head_differences = run_representation_heads(
            cfg, resnet_caches, vit_caches, output_dir
        )
        concept_comparison = run_resnet_concepts(cfg, resnet_caches, output_dir)
    elif args.phase == "report":
        performance = pd.read_csv(output_dir / "performance_metrics.csv")
        performance_differences = pd.read_csv(
            output_dir / "performance_paired_differences.csv"
        )
        head_metrics = pd.read_csv(output_dir / "representation_head_metrics.csv")
        head_differences = pd.read_csv(output_dir / "representation_head_differences.csv")
        concept_comparison = pd.read_csv(output_dir / "concept_comparison.csv")
    else:
        performance = performance_differences = None
        head_metrics = head_differences = concept_comparison = None
    if args.phase == "representations":
        print(f"representation outputs: {output_dir}")
        return

    experiment_cohort = cohort if args.limit is None else cohort.head(int(args.limit)).copy()
    if args.phase in {"all", "spatial"}:
        spatial_results = run_spatial_comparison(
            cfg, experiment_cohort, image_dir, transform, device, resnet, vit, output_dir
        )
        faithfulness = summarize_spatial(cfg, spatial_results, output_dir)
        save_visualizations(cfg, experiment_cohort, image_dir, output_dir)
    elif args.phase in {"sanity", "report"}:
        faithfulness = pd.read_csv(output_dir / "faithfulness_summary.csv")
    else:
        faithfulness = None
    if args.phase == "spatial":
        print(f"spatial outputs: {output_dir}")
        return

    if args.phase in {"all", "sanity"}:
        sanity = run_sanity_checks(
            cfg, experiment_cohort, image_dir, transform, device, resnet, vit, output_dir
        )
    elif args.phase == "report":
        sanity = pd.read_csv(output_dir / "sanity_metrics.csv")
    else:
        sanity = None
    if args.phase == "sanity":
        print(f"sanity outputs: {output_dir}")
        return

    write_report(
        cfg,
        output_dir,
        (resnet_checkpoint, vit_checkpoint),
        cohort,
        duplicate_summary,
        performance,
        performance_differences,
        faithfulness,
        concept_comparison,
        head_metrics,
        head_differences,
        sanity,
    )
    summary = {
        "resnet_checkpoint_epoch": int(resnet_checkpoint["epoch"]),
        "vit_checkpoint_epoch": int(vit_checkpoint["epoch"]),
        "validation_n": int(len(merged)),
        "spatial_cohort_n": int(len(cohort)),
        "informative_n": int((cohort["selection_reason"] == "all_informative_cases").sum()),
        "duplicate_audit": duplicate_summary,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"report: {output_dir / 'cross_model_report.md'}")


if __name__ == "__main__":
    main()
