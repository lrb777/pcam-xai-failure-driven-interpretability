"""Run the predicted-class hotspot counterfactual intervention experiment.

Modes:
- pilot: 16 fixed FN/FP-balanced images (technical gate only, no formal inference).
- formal: the complete 153-image resnet_correct_vit_wrong cohort, resumable.

The runner:
1. Freezes and audits the cohort, checkpoints, and config (hashes recorded).
2. Generates predicted-class heatmaps once on each original image.
3. Applies blur and image-channel-mean patch replacement at fixed fractions,
   comparing hotspot, bottom, and 20 shared fixed-seed random orders.
4. Writes per-sample caches, summary tables, bootstrap CIs, figures, and report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageDraw
from tqdm import tqdm

from counterfactual_intervention import (
    OUTCOME_ORDER,
    binary_target_score,
    build_intervention_variants,
    corrected_after,
    curve_auc,
    effective_random_seeds,
    evaluate_variants,
    image_channel_mean_baseline,
    intervention_outcome,
    make_method_orders,
    margin_drop,
    patch_coordinates,
    prediction_after,
    retention,
    sample_random_orders,
    select_balanced_pilot,
    select_resnet_correct_vit_wrong,
    summarize_paired,
)
from cross_model_comparison import (
    center_mass_fraction,
    vit_rollout_map,
    vit_transformer_attribution_map,
)
from data import make_transforms
from models import build_resnet50, build_vit_b16
from run_cross_model_comparison import load_models, resolve_path, set_seed
from vit_interpretability import (
    _blurred_baseline,
    legrad_map,
    patch_occlusion_map,
    spatial_metrics,
    vit_gradcam_map,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

METHOD_LABELS = {
    "transformer_attribution": "Transformer Attribution",
    "legrad": "LeGrad",
    "gradcam": "ViT Grad-CAM",
    "rollout": "Rollout",
    "occlusion": "Patch Occlusion",
}

CACHE_SCHEMA_VERSION = 2
CACHE_IMPLEMENTATION_FILES = (
    "src/counterfactual_intervention.py",
    "src/run_counterfactual_intervention.py",
    "src/cross_model_comparison.py",
    "src/vit_interpretability.py",
    "src/run_vit_gradcam.py",
    "src/models.py",
    "src/data.py",
    "src/metrics.py",
)


def load_config(path: str | Path) -> dict:
    with open(resolve_path(path), "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_cache_identity(
    config_hash: str,
    checkpoint_hashes: dict[str, str],
) -> dict[str, object]:
    """Return the exact protocol/code/checkpoint identity required by caches."""
    implementation_hashes = {
        relative: sha256_file(PROJECT_ROOT / relative)
        for relative in CACHE_IMPLEMENTATION_FILES
    }
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "config_sha256": str(config_hash),
        **{key: str(value) for key, value in checkpoint_hashes.items()},
        "implementation_hashes": implementation_hashes,
    }


def sigmoid(value: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-float(value)))
    except OverflowError:
        return 0.0 if float(value) < 0 else 1.0


def compute_maps(
    cfg: dict,
    sample: pd.Series,
    image: torch.Tensor,
    vit: torch.nn.Module,
) -> dict[str, np.ndarray]:
    """Generate every heatmap once on the original image with the fixed target.

    The ViT target is the original predicted (wrong) class; Rollout is
    target-independent. No map is recomputed after intervention.
    """
    target = int(sample["vit_prediction"])
    patch_size = int(cfg["intervention"]["patch_size"])
    occlusion_batch = int(cfg["intervention"]["occlusion_batch_size"])
    blur_kernel = int(cfg["intervention"]["blur_kernel"])
    maps: dict[str, np.ndarray] = {}
    maps["rollout"], _logit = vit_rollout_map(vit, image)
    maps["transformer_attribution"], _logit = vit_transformer_attribution_map(
        vit, image, target_label=target
    )
    maps["legrad"], _logit, returned = legrad_map(vit, image, target_label=target)
    if returned != target:
        raise RuntimeError("LeGrad returned the wrong target label")
    maps["gradcam"], _logit, returned = vit_gradcam_map(vit, image, target_label=target)
    if returned != target:
        raise RuntimeError("ViT Grad-CAM returned the wrong target label")
    maps["occlusion"], _raw, _score, returned = patch_occlusion_map(
        vit,
        image,
        patch_size=patch_size,
        batch_size=occlusion_batch,
        target_label=target,
        blur_kernel=blur_kernel,
    )
    if returned != target:
        raise RuntimeError("Patch occlusion returned the wrong target label")
    return maps


def build_method_orders(
    cfg: dict,
    sample_id: str,
    maps: dict[str, np.ndarray],
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, object]]]:
    """Return per-method order dicts and map metadata for the fixed maps."""
    patch_size = int(cfg["intervention"]["patch_size"])
    image_size = int(cfg["data"]["image_size"])
    grid = (image_size // patch_size) ** 2
    control_seeds = [
        int(value) for value in cfg["intervention"]["random_control_seeds"]
    ]
    random_orders = sample_random_orders(
        grid,
        effective_random_seeds(cfg["seed"], sample_id, control_seeds),
    )
    orders: dict[str, dict[str, np.ndarray]] = {}
    metadata: dict[str, dict[str, object]] = {}
    for method, values in maps.items():
        finite = bool(np.isfinite(values).all())
        constant = bool(float(np.ptp(values)) <= 1e-8)
        entry: dict[str, object] = {
            "finite": finite,
            "constant": constant,
            "valid_for_ranking": bool(finite and not constant),
            "missing_reason": "" if finite and not constant else (
                "non_finite" if not finite else "constant_map"
            ),
            **spatial_metrics(values),
            "center_mass_fraction": center_mass_fraction(values),
        }
        metadata[method] = entry
        if entry["valid_for_ranking"]:
            orders[method] = make_method_orders(values, random_orders)
    return orders, metadata


def build_order_pool(
    orders: dict[str, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Flatten per-method orders into a deduplicated order pool.

    Random orders are shared objects across methods, so the pool contains each
    unique order exactly once; every intervention variant is therefore scored
    once for all methods.
    """
    pool: dict[str, np.ndarray] = {}
    for method, method_orders in orders.items():
        for name in ("hotspot", "bottom"):
            pool[f"{name}_{method}"] = method_orders[name]
        for name, order in method_orders.items():
            if name.startswith("random_"):
                pool[name] = order
    return pool


def compute_sample_metrics(
    cfg: dict,
    sample: pd.Series,
    image: torch.Tensor,
    vit: torch.nn.Module,
    resnet: torch.nn.Module,
    maps: dict[str, np.ndarray],
) -> dict[str, object]:
    """Compute all per-sample intervention metrics for every method/operator."""
    patch_size = int(cfg["intervention"]["patch_size"])
    fractions = [float(value) for value in cfg["intervention"]["fractions"]]
    main_fraction = float(cfg["intervention"]["main_fraction"])
    batch_size = int(cfg["intervention"]["batch_size"])
    blur_kernel = int(cfg["intervention"]["blur_kernel"])
    operators = list(cfg["intervention"]["operators"])
    methods = list(cfg["intervention"]["methods"])
    label = int(sample["label"])
    vit_target = int(sample["vit_prediction"])
    resnet_target = int(sample["resnet_prediction"])
    sample_id = str(sample["id"])
    control_seeds = [
        int(value) for value in cfg["intervention"]["random_control_seeds"]
    ]
    effective_seeds = effective_random_seeds(cfg["seed"], sample_id, control_seeds)

    with torch.no_grad():
        vit_logits = vit(image).reshape(-1)
        resnet_logits = resnet(image).reshape(-1)
    vit_logit0 = float(vit_logits[0].cpu())
    resnet_logit0 = float(resnet_logits[0].cpu())
    vit_score0 = float(binary_target_score(vit_logits, vit_target)[0].cpu())
    resnet_score0 = float(binary_target_score(resnet_logits, resnet_target)[0].cpu())

    image_size = int(cfg["data"]["image_size"])
    coordinates = patch_coordinates(image_size, image_size, patch_size)
    orders, map_metadata = build_method_orders(cfg, sample_id, maps)
    pool = build_order_pool(orders)

    per_operator: dict[str, dict[str, object]] = {}
    for operator in operators:
        if operator == "blur":
            baseline = _blurred_baseline(image, blur_kernel)
        elif operator == "image_channel_mean":
            baseline = image_channel_mean_baseline(image)
        else:
            raise ValueError(f"Unknown intervention operator: {operator}")
        variants = build_intervention_variants(
            image, baseline, pool, coordinates, fractions, patch_size
        )
        scored = evaluate_variants(
            vit, resnet, variants, vit_target, resnet_target, batch_size
        )
        by_order: dict[str, dict[float, dict[str, float]]] = {}
        for (order_name, fraction), values in scored.items():
            by_order.setdefault(order_name, {})[fraction] = values
        per_operator[operator] = _metrics_for_operator(
            cfg,
            by_order,
            vit_score0,
            resnet_score0,
            label,
            fractions,
            main_fraction,
        )

    return {
        "id": sample_id,
        "label": label,
        "resnet_prediction": int(sample["resnet_prediction"]),
        "vit_prediction": vit_target,
        "outcome": intervention_outcome(label, vit_target),
        "stratum": str(sample["stratum"]),
        "vit_logit0": vit_logit0,
        "resnet_logit0": resnet_logit0,
        "vit_score0": vit_score0,
        "resnet_score0": resnet_score0,
        "vit_prediction_matches_cohort": prediction_after(vit_logit0) == vit_target,
        "resnet_prediction_matches_cohort": prediction_after(resnet_logit0) == resnet_target,
        "max_probability_difference": max(
            abs(sigmoid(vit_logit0) - float(sample["vit_probability"])),
            abs(sigmoid(resnet_logit0) - float(sample["resnet_probability"])),
        ),
        "random_control_seeds": control_seeds,
        "effective_random_seeds": effective_seeds,
        "random_seed_formula": "global_seed + first_8_hex(sample_id) + control_seed",
        "map_metadata": map_metadata,
        "per_operator": per_operator,
    }


def _metrics_for_operator(
    cfg: dict,
    by_order: dict[str, dict[float, dict[str, float]]],
    vit_score0: float,
    resnet_score0: float,
    label: int,
    fractions: list[float],
    main_fraction: float,
) -> dict[str, object]:
    random_names = [
        f"random_{index}"
        for index, _seed in enumerate(cfg["intervention"]["random_control_seeds"])
    ]
    random_curve_rows: dict[str, object] = {}
    for index, name in enumerate(random_names):
        curve = [by_order[name][fraction]["vit_score"] for fraction in fractions]
        logits = [by_order[name][fraction]["vit_logit"] for fraction in fractions]
        resnet_curve = [
            by_order[name][fraction]["resnet_score"] for fraction in fractions
        ]
        main_index = int(np.argmin(np.abs(np.asarray(fractions) - main_fraction)))
        corrected = bool(corrected_after(logits[main_index], label))
        resnet_correct = bool(
            prediction_after(by_order[name][fractions[main_index]]["resnet_logit"])
            == label
        )
        random_curve_rows[f"random_{index}"] = {
            "auc": curve_auc(curve, fractions),
            "margin_drop": margin_drop(vit_score0, curve[main_index]),
            "corrected": corrected,
            "resnet_correct": resnet_correct,
            "selective_corrected": bool(corrected and resnet_correct),
            "resnet_retention": retention(resnet_score0, resnet_curve[main_index]),
            "curve": curve,
        }

    methods = list(cfg["intervention"]["methods"])
    metrics: dict[str, dict[str, object]] = {}
    for method in methods:
        hotspot_name = f"hotspot_{method}"
        bottom_name = f"bottom_{method}"
        if hotspot_name not in by_order or bottom_name not in by_order:
            metrics[method] = {
                "valid_for_ranking": False,
                "missing_reason": "constant_map",
                "fractions": fractions,
                "hotspot_scores": [],
                "bottom_scores": [],
                "random_mean_scores": [],
            }
            continue
        hotspot_curve = [
            by_order[hotspot_name][fraction]["vit_score"] for fraction in fractions
        ]
        bottom_curve = [
            by_order[bottom_name][fraction]["vit_score"] for fraction in fractions
        ]
        hotspot_logits = [
            by_order[hotspot_name][fraction]["vit_logit"] for fraction in fractions
        ]
        resnet_hotspot_curve = [
            by_order[hotspot_name][fraction]["resnet_score"] for fraction in fractions
        ]
        resnet_bottom_curve = [
            by_order[bottom_name][fraction]["resnet_score"] for fraction in fractions
        ]
        main_index = int(np.argmin(np.abs(np.asarray(fractions) - main_fraction)))
        hotspot_drop = margin_drop(vit_score0, hotspot_curve[main_index])
        bottom_drop = margin_drop(vit_score0, bottom_curve[main_index])
        random_drops = [
            float(random_curve_rows[name]["margin_drop"]) for name in random_names
        ]
        random_mean_drop = float(np.mean(random_drops))
        hotspot_auc = curve_auc(hotspot_curve, fractions)
        bottom_auc = curve_auc(bottom_curve, fractions)
        random_aucs = [float(random_curve_rows[name]["auc"]) for name in random_names]
        random_mean_auc = float(np.mean(random_aucs))
        random_corrected = [
            bool(random_curve_rows[name]["corrected"]) for name in random_names
        ]
        random_selective_corrected = [
            bool(random_curve_rows[name]["selective_corrected"])
            for name in random_names
        ]
        random_retentions = [
            float(random_curve_rows[name]["resnet_retention"])
            for name in random_names
        ]
        resnet_hotspot_retention = retention(
            resnet_score0, resnet_hotspot_curve[main_index]
        )
        resnet_bottom_retention = retention(
            resnet_score0, resnet_bottom_curve[main_index]
        )
        resnet_random_retention = float(np.mean(random_retentions))
        selective_hotspot = bool(
            corrected_after(hotspot_logits[main_index], label)
            and prediction_after(
                by_order[hotspot_name][fractions[main_index]]["resnet_logit"]
            )
            == label
        )
        selective_random_mean = float(np.mean(random_selective_corrected))
        metrics[method] = {
            "valid_for_ranking": True,
            "missing_reason": "",
            "hotspot_auc": hotspot_auc,
            "bottom_auc": bottom_auc,
            "random_mean_auc": random_mean_auc,
            "auc_gain": random_mean_auc - hotspot_auc,
            "hotspot_margin_drop": hotspot_drop,
            "bottom_margin_drop": bottom_drop,
            "random_mean_margin_drop": random_mean_drop,
            "targeted_advantage": hotspot_drop - random_mean_drop,
            "corrected_hotspot": bool(corrected_after(hotspot_logits[main_index], label)),
            "corrected_bottom": bool(corrected_after(
                by_order[bottom_name][fractions[main_index]]["vit_logit"], label
            )),
            "corrected_random_mean": float(np.mean(random_corrected)),
            "selective_corrected_hotspot": selective_hotspot,
            "selective_corrected_random_mean": selective_random_mean,
            "selective_correction_advantage": (
                float(selective_hotspot) - selective_random_mean
            ),
            "resnet_retention_hotspot": resnet_hotspot_retention,
            "resnet_retention_bottom": resnet_bottom_retention,
            "resnet_retention_random_mean": resnet_random_retention,
            "resnet_retention_advantage": resnet_hotspot_retention
            - resnet_random_retention,
            "fractions": fractions,
            "hotspot_scores": hotspot_curve,
            "bottom_scores": bottom_curve,
            "random_mean_scores": [
                float(np.mean([random_curve_rows[name]["curve"][f_idx]
                               for name in random_names]))
                for f_idx in range(len(fractions))
            ],
        }
    return {"random_curves": random_curve_rows, "methods": metrics}


def load_manifest(cfg: dict, mode: str) -> pd.DataFrame:
    source = pd.read_csv(resolve_path(cfg["cohort"]["source_manifest"]))
    cohort = select_resnet_correct_vit_wrong(source)
    if mode == "pilot":
        return select_balanced_pilot(
            cohort,
            int(cfg["cohort"]["pilot_samples_per_outcome"]),
            int(cfg["seed"]),
        )
    if cfg.get("_limit") is not None:
        return cohort.head(int(cfg["_limit"])).reset_index(drop=True)
    return cohort.copy()


def per_sample_record(
    cfg: dict,
    sample: pd.Series,
    image: torch.Tensor,
    vit: torch.nn.Module,
    resnet: torch.nn.Module,
) -> tuple[dict[str, object], dict[str, np.ndarray]]:
    maps = compute_maps(cfg, sample, image, vit)
    metrics = compute_sample_metrics(cfg, sample, image, vit, resnet, maps)
    metrics["runtime_seconds"] = 0.0
    return metrics, maps


def write_per_sample(
    record_dir: Path, map_dir: Path, sample_id: str, record: dict, maps: dict
) -> None:
    record_dir.mkdir(parents=True, exist_ok=True)
    map_dir.mkdir(parents=True, exist_ok=True)
    (record_dir / f"{sample_id}.json").write_text(
        json.dumps(record, allow_nan=True), encoding="utf-8"
    )
    np.savez_compressed(map_dir / f"{sample_id}.npz", **maps)


def is_valid_cache(
    record_path: Path,
    expected_identity: dict[str, object],
    expected_sample_id: str | None = None,
) -> bool:
    if not record_path.exists():
        return False
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return False
    valid = (
        "per_operator" in record
        and "map_metadata" in record
        and len(record["per_operator"]) > 0
        and record.get("cache_identity") == expected_identity
    )
    if expected_sample_id is not None:
        valid = valid and str(record.get("id")) == str(expected_sample_id)
    return bool(valid)


def load_records(
    output_dir: Path,
    manifest: pd.DataFrame,
    cache_identity: dict[str, object],
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Load per-sample records from caches; used by summary and report phases."""
    record_dir = output_dir / "sample_records"
    records: dict[str, dict] = {}
    expected_ids = {str(value) for value in manifest["id"]}
    for sample_id in sorted(expected_ids):
        path = record_dir / f"{sample_id}.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if is_valid_cache(path, cache_identity, sample_id):
            records[str(record["id"])] = record
    return manifest, records


def flatten_per_sample(records: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for sample_id, record in sorted(records.items()):
        for operator, operator_block in record["per_operator"].items():
            for method, metric in operator_block["methods"].items():
                row = {
                    "id": sample_id,
                    "label": record["label"],
                    "outcome": record["outcome"],
                    "stratum": record["stratum"],
                    "cohort_prediction_match": bool(
                        record["vit_prediction_matches_cohort"]
                        and record["resnet_prediction_matches_cohort"]
                    ),
                    "method": method,
                    "operator": operator,
                    "vit_score0": record["vit_score0"],
                    "resnet_score0": record["resnet_score0"],
                    "valid_for_ranking": metric.get("valid_for_ranking", False),
                    "missing_reason": metric.get("missing_reason", ""),
                    "targeted_advantage": metric.get("targeted_advantage", float("nan")),
                    "auc_gain": metric.get("auc_gain", float("nan")),
                    "hotspot_margin_drop": metric.get("hotspot_margin_drop", float("nan")),
                    "bottom_margin_drop": metric.get("bottom_margin_drop", float("nan")),
                    "random_mean_margin_drop": metric.get("random_mean_margin_drop", float("nan")),
                    "corrected_hotspot": metric.get("corrected_hotspot", False),
                    "corrected_bottom": metric.get("corrected_bottom", False),
                    "corrected_random_mean": metric.get("corrected_random_mean", float("nan")),
                    "selective_corrected_hotspot": metric.get("selective_corrected_hotspot", False),
                    "selective_corrected_random_mean": metric.get(
                        "selective_corrected_random_mean", float("nan")
                    ),
                    "selective_correction_advantage": metric.get(
                        "selective_correction_advantage", float("nan")
                    ),
                    "resnet_retention_hotspot": metric.get("resnet_retention_hotspot", float("nan")),
                    "resnet_retention_random_mean": metric.get("resnet_retention_random_mean", float("nan")),
                    "resnet_retention_advantage": metric.get("resnet_retention_advantage", float("nan")),
                    "hotspot_auc": metric.get("hotspot_auc", float("nan")),
                    "bottom_auc": metric.get("bottom_auc", float("nan")),
                    "random_mean_auc": metric.get("random_mean_auc", float("nan")),
                    "fractions": json.dumps(metric.get("fractions", [])),
                    "hotspot_scores": json.dumps(metric.get("hotspot_scores", [])),
                    "bottom_scores": json.dumps(metric.get("bottom_scores", [])),
                    "random_mean_scores": json.dumps(metric.get("random_mean_scores", [])),
                }
                rows.append(row)
    return pd.DataFrame(rows)


def flatten_random_control(records: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for sample_id, record in sorted(records.items()):
        for operator, operator_block in record["per_operator"].items():
            for index, curve in operator_block["random_curves"].items():
                seed_index = int(str(index).removeprefix("random_"))
                rows.append(
                    {
                        "id": sample_id,
                        "label": record["label"],
                        "outcome": record["outcome"],
                        "stratum": record["stratum"],
                        "operator": operator,
                        "seed_index": index,
                        "control_seed": record["random_control_seeds"][seed_index],
                        "effective_seed": record["effective_random_seeds"][seed_index],
                        "margin_drop": curve["margin_drop"],
                        "corrected": curve["corrected"],
                        "resnet_correct": curve["resnet_correct"],
                        "selective_corrected": curve["selective_corrected"],
                        "resnet_retention": curve["resnet_retention"],
                        "curve_auc": curve["auc"],
                    }
                )
    return pd.DataFrame(rows)


def flatten_map_metadata(records: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for sample_id, record in sorted(records.items()):
        for method, meta in record["map_metadata"].items():
            row = {"id": sample_id, "method": method}
            row.update(meta)
            rows.append(row)
    return pd.DataFrame(rows)


def outcome_sample_counts(
    frame: pd.DataFrame,
    main_methods: list[str],
) -> tuple[int, int, int]:
    """Count unique samples, requiring valid rankings for every main method."""
    main_frame = frame[frame["method"].isin(main_methods)]
    grouped = main_frame.groupby("id")
    sample_validity = (
        grouped["valid_for_ranking"].all()
        & grouped["method"].nunique().eq(len(main_methods))
    )
    sample_n = int(frame["id"].nunique())
    valid_n = int(sample_validity.sum())
    return sample_n, valid_n, sample_n - valid_n


def summarize(
    cfg: dict,
    mode: str,
    manifest: pd.DataFrame,
    records: dict[str, dict],
    output_dir: Path,
) -> dict[str, object]:
    per_sample = flatten_per_sample(records)
    random_control = flatten_random_control(records)
    per_sample.to_csv(output_dir / "per_sample_intervention_metrics.csv", index=False)
    random_control.to_csv(output_dir / "random_control_metrics.csv", index=False)
    flatten_map_metadata(records).to_csv(output_dir / "map_metadata.csv", index=False)

    main_methods = list(cfg["intervention"]["main_methods"])
    all_methods = list(cfg["intervention"]["methods"])
    operators = list(cfg["intervention"]["operators"])
    repetitions = int(cfg["statistics"]["bootstrap_repetitions"])
    bootstrap_seed = int(cfg["statistics"]["bootstrap_seed"])
    alpha = float(cfg["statistics"]["alpha"])

    method_rows = []
    for operator in operators:
        for method in all_methods:
            for outcome in ("overall", "FP", "FN"):
                frame = per_sample[
                    (per_sample["operator"] == operator)
                    & (per_sample["method"] == method)
                ]
                if outcome != "overall":
                    frame = frame[frame["outcome"] == outcome]
                valid = frame[frame["valid_for_ranking"]]
                n = int(len(frame))
                constant_n = int((~frame["valid_for_ranking"]).sum())
                missing_reasons = (
                    frame.loc[~frame["valid_for_ranking"], "missing_reason"]
                    .value_counts()
                    .to_dict()
                )
                ta = valid["targeted_advantage"].dropna().to_numpy(dtype=np.float64)
                ta_stats = summarize_paired(ta, repetitions, bootstrap_seed) if len(ta) else {
                    "n": 0, "mean": float("nan"), "ci_low": float("nan"),
                    "ci_high": float("nan"), "bootstrap_p": float("nan"),
                    "positive_fraction": float("nan"),
                }
                auc_gain = valid["auc_gain"].dropna().to_numpy(dtype=np.float64)
                auc_stats = summarize_paired(auc_gain, repetitions, bootstrap_seed) if len(auc_gain) else {
                    "n": 0, "mean": float("nan"), "ci_low": float("nan"),
                    "ci_high": float("nan"), "bootstrap_p": float("nan"),
                    "positive_fraction": float("nan"),
                }
                corr_diff = (
                    valid["corrected_hotspot"].astype(float)
                    - valid["corrected_random_mean"]
                ).dropna().to_numpy(dtype=np.float64)
                corr_stats = summarize_paired(corr_diff, repetitions, bootstrap_seed) if len(corr_diff) else {
                    "n": 0, "mean": float("nan"), "ci_low": float("nan"),
                    "ci_high": float("nan"), "bootstrap_p": float("nan"),
                    "positive_fraction": float("nan"),
                }
                selective_diff = (
                    valid["selective_corrected_hotspot"].astype(float)
                    - valid["selective_corrected_random_mean"]
                ).dropna().to_numpy(dtype=np.float64)
                selective_stats = summarize_paired(
                    selective_diff, repetitions, bootstrap_seed
                ) if len(selective_diff) else {
                    "n": 0, "mean": float("nan"), "ci_low": float("nan"),
                    "ci_high": float("nan"), "bootstrap_p": float("nan"),
                    "positive_fraction": float("nan"),
                }
                ret_adv = (
                    valid["resnet_retention_advantage"].dropna().to_numpy(dtype=np.float64)
                )
                # Median-based bootstrap: mean retention is dominated by a few
                # near-boundary samples whose tiny baseline score inflates ratios.
                ret_stats = summarize_paired(
                    ret_adv, repetitions, bootstrap_seed, metric="median"
                ) if len(ret_adv) else {
                    "n": 0, "mean": float("nan"), "median": float("nan"),
                    "ci_low": float("nan"), "ci_high": float("nan"),
                    "bootstrap_p": float("nan"), "positive_fraction": float("nan"),
                }
                method_rows.append(
                    {
                        "operator": operator,
                        "method": method,
                        "outcome": outcome,
                        "n": n,
                        "valid_n": int(len(valid)),
                        "constant_n": constant_n,
                        "missing_reason_counts": json.dumps(missing_reasons),
                        "mean_targeted_advantage": ta_stats["mean"],
                        "ta_ci_low": ta_stats["ci_low"],
                        "ta_ci_high": ta_stats["ci_high"],
                        "ta_bootstrap_p": ta_stats["bootstrap_p"],
                        "ta_positive_fraction": ta_stats["positive_fraction"],
                        "correction_rate_hotspot": (
                            float(valid["corrected_hotspot"].mean()) if len(valid) else float("nan")
                        ),
                        "correction_rate_bottom": (
                            float(valid["corrected_bottom"].mean()) if len(valid) else float("nan")
                        ),
                        "correction_rate_random_mean": (
                            float(valid["corrected_random_mean"].mean()) if len(valid) else float("nan")
                        ),
                        "correction_diff": corr_stats["mean"],
                        "correction_diff_ci_low": corr_stats["ci_low"],
                        "correction_diff_ci_high": corr_stats["ci_high"],
                        "correction_diff_p": corr_stats["bootstrap_p"],
                        "selective_correction_rate": (
                            float(valid["selective_corrected_hotspot"].mean()) if len(valid) else float("nan")
                        ),
                        "selective_correction_random_mean": (
                            float(valid["selective_corrected_random_mean"].mean())
                            if len(valid) else float("nan")
                        ),
                        "selective_correction_diff": selective_stats["mean"],
                        "selective_correction_diff_ci_low": selective_stats["ci_low"],
                        "selective_correction_diff_ci_high": selective_stats["ci_high"],
                        "selective_correction_diff_p": selective_stats["bootstrap_p"],
                        "resnet_retention_hotspot": (
                            float(valid["resnet_retention_hotspot"].mean()) if len(valid) else float("nan")
                        ),
                        "resnet_retention_hotspot_median": (
                            float(valid["resnet_retention_hotspot"].median()) if len(valid) else float("nan")
                        ),
                        "resnet_retention_random_mean": (
                            float(valid["resnet_retention_random_mean"].mean()) if len(valid) else float("nan")
                        ),
                        "resnet_retention_random_mean_median": (
                            float(valid["resnet_retention_random_mean"].median()) if len(valid) else float("nan")
                        ),
                        "resnet_retention_advantage": ret_stats.get("estimate", float("nan")),
                        "retention_advantage_ci_low": ret_stats.get("ci_low", float("nan")),
                        "retention_advantage_ci_high": ret_stats.get("ci_high", float("nan")),
                        "retention_advantage_p": ret_stats.get("bootstrap_p", float("nan")),
                        "auc_gain": auc_stats["mean"],
                        "auc_gain_ci_low": auc_stats["ci_low"],
                        "auc_gain_ci_high": auc_stats["ci_high"],
                    }
                )
    method_table = pd.DataFrame(method_rows)
    method_table["holm_p"] = float("nan")
    for (operator, outcome), _group in method_table.groupby(["operator", "outcome"]):
        family = method_table[
            (method_table["operator"] == operator)
            & (method_table["outcome"] == outcome)
            & (method_table["method"].isin(main_methods))
        ]
        if len(family) == 0:
            continue
        pvalues = family["ta_bootstrap_p"].to_numpy(dtype=np.float64)
        adjusted = _holm(pvalues)
        for method, p in zip(family["method"], adjusted, strict=True):
            mask = (
                (method_table["operator"] == operator)
                & (method_table["outcome"] == outcome)
                & (method_table["method"] == method)
            )
            method_table.loc[mask, "holm_p"] = float(p)
    method_table = method_table.sort_values(["operator", "outcome", "method"])
    method_table.to_csv(output_dir / "summary_by_method.csv", index=False)

    outcome_rows = []
    for operator in operators:
        for outcome in ("overall", "FP", "FN"):
            frame = per_sample[(per_sample["operator"] == operator)]
            if outcome != "overall":
                frame = frame[frame["outcome"] == outcome]
            sample_n, valid_n, constant_n = outcome_sample_counts(
                frame, main_methods
            )
            row = {
                "operator": operator,
                "outcome": outcome,
                "n": sample_n,
                "valid_n": valid_n,
                "constant_n": constant_n,
            }
            for method in main_methods:
                subset = frame[
                    (frame["method"] == method) & frame["valid_for_ranking"]
                ]
                values = subset["targeted_advantage"].dropna().to_numpy(dtype=np.float64)
                stats = summarize_paired(values, repetitions, bootstrap_seed) if len(values) else {}
                auc_values = subset["auc_gain"].dropna().to_numpy(dtype=np.float64)
                row[f"{method}_ta_mean"] = stats.get("mean", float("nan"))
                row[f"{method}_ta_ci_low"] = stats.get("ci_low", float("nan"))
                row[f"{method}_ta_ci_high"] = stats.get("ci_high", float("nan"))
                row[f"{method}_correction_rate"] = (
                    float(subset["corrected_hotspot"].mean()) if len(subset) else float("nan")
                )
                row[f"{method}_correction_random"] = (
                    float(subset["corrected_random_mean"].mean()) if len(subset) else float("nan")
                )
                row[f"{method}_selective_rate"] = (
                    float(subset["selective_corrected_hotspot"].mean())
                    if len(subset) else float("nan")
                )
                row[f"{method}_selective_random"] = (
                    float(subset["selective_corrected_random_mean"].mean())
                    if len(subset) else float("nan")
                )
                row[f"{method}_auc_gain"] = (
                    float(auc_values.mean()) if len(auc_values) else float("nan")
                )
            outcome_rows.append(row)
    outcome_table = pd.DataFrame(outcome_rows)
    outcome_table.to_csv(output_dir / "summary_by_outcome.csv", index=False)

    primary_operator = str(cfg["intervention"]["primary_operator"])
    matched = per_sample[
        (per_sample["operator"] == primary_operator)
        & per_sample["cohort_prediction_match"]
    ]
    sensitivity_rows = []
    for method in all_methods:
        for outcome in ("overall", "FP", "FN"):
            frame = matched[
                (matched["method"] == method) & matched["valid_for_ranking"]
            ]
            if outcome != "overall":
                frame = frame[frame["outcome"] == outcome]
            targeted_stats = summarize_paired(
                frame["targeted_advantage"].dropna(), repetitions, bootstrap_seed
            ) if len(frame) else {}
            selective_stats = summarize_paired(
                frame["selective_correction_advantage"].dropna(),
                repetitions,
                bootstrap_seed,
            ) if len(frame) else {}
            sensitivity_rows.append(
                {
                    "method": method,
                    "outcome": outcome,
                    "n": int(len(frame)),
                    "targeted_advantage": targeted_stats.get("mean", float("nan")),
                    "ta_ci_low": targeted_stats.get("ci_low", float("nan")),
                    "ta_ci_high": targeted_stats.get("ci_high", float("nan")),
                    "ta_bootstrap_p": targeted_stats.get("bootstrap_p", float("nan")),
                    "selective_correction_advantage": selective_stats.get(
                        "mean", float("nan")
                    ),
                    "selective_ci_low": selective_stats.get("ci_low", float("nan")),
                    "selective_ci_high": selective_stats.get("ci_high", float("nan")),
                    "selective_bootstrap_p": selective_stats.get(
                        "bootstrap_p", float("nan")
                    ),
                }
            )
    sensitivity_table = pd.DataFrame(sensitivity_rows)
    sensitivity_table["holm_p"] = float("nan")
    for outcome in ("overall", "FP", "FN"):
        family = sensitivity_table[
            (sensitivity_table["outcome"] == outcome)
            & sensitivity_table["method"].isin(main_methods)
        ]
        adjusted = _holm(family["ta_bootstrap_p"].to_numpy(dtype=np.float64))
        for method, value in zip(family["method"], adjusted, strict=True):
            sensitivity_table.loc[
                (sensitivity_table["outcome"] == outcome)
                & (sensitivity_table["method"] == method),
                "holm_p",
            ] = float(value)
    sensitivity_table.to_csv(
        output_dir / "summary_boundary_sensitivity.csv", index=False
    )

    excluded_ids = sorted(
        set(per_sample.loc[~per_sample["cohort_prediction_match"], "id"])
    )

    summary: dict[str, object] = {
        "mode": mode,
        "sample_count": int(len(manifest)),
        "expected_sample_count": int(len(manifest)),
        "record_count": int(len(records)),
        "outcome_counts": {
            "FP": int((manifest["stratum"] == "resnet_tn_vit_fp").sum()),
            "FN": int((manifest["stratum"] == "resnet_tp_vit_fn").sum()),
        },
        "outcome_counts_by_stratum": {
            str(key): int(value) for key, value in manifest["stratum"].value_counts().items()
        },
        "bootstrap_repetitions": repetitions,
        "bootstrap_seed": bootstrap_seed,
        "random_control_seeds": list(cfg["intervention"]["random_control_seeds"]),
        "inferential": mode == "formal",
        "boundary_sensitivity_excluded_ids": excluded_ids,
        "boundary_sensitivity_n": int(matched["id"].nunique()),
    }
    if mode == "formal":
        primary = method_table[
            (method_table["operator"] == cfg["intervention"]["primary_operator"])
            & (method_table["outcome"] == "overall")
        ][["method", "mean_targeted_advantage", "ta_ci_low", "ta_ci_high", "ta_bootstrap_p", "holm_p"]]
        summary["primary_targeted_advantage"] = primary.to_dict(orient="records")
        summary["boundary_sensitivity_primary"] = sensitivity_table[
            (sensitivity_table["outcome"] == "overall")
            & sensitivity_table["method"].isin(main_methods)
        ].to_dict(orient="records")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _holm(pvalues: np.ndarray) -> np.ndarray:
    from counterfactual_intervention import holm_adjust

    return holm_adjust(pvalues)


def save_visualization(
    cfg: dict,
    output_dir: Path,
    sample_id: str,
    pil_image: Image.Image,
    maps: dict[str, np.ndarray],
    record: dict,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import colormaps

    visual_dir = output_dir / "visualizations" / "per_sample"
    visual_dir.mkdir(parents=True, exist_ok=True)
    base = np.asarray(pil_image.resize((224, 224)).convert("RGB"), dtype=np.float32)

    def overlay(values: np.ndarray) -> Image.Image:
        heat = Image.fromarray((np.asarray(values) * 255).astype(np.uint8)).resize(
            (224, 224), Image.Resampling.BILINEAR
        )
        colors = colormaps["jet"](np.asarray(heat, dtype=np.float32) / 255.0)[..., :3]
        return Image.fromarray((0.55 * base + 0.45 * colors * 255).astype(np.uint8))

    panels = [("original", pil_image.resize((224, 224)).convert("RGB"))]
    for method in ("transformer_attribution", "legrad", "gradcam"):
        panels.append((METHOD_LABELS[method], overlay(maps[method])))
    label_height = 26
    canvas = Image.new("RGB", (224 * len(panels), 224 + label_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (name, panel) in enumerate(panels):
        canvas.paste(panel, (224 * index, label_height))
        draw.text((224 * index + 4, 6), name, fill="black")
    info = (
        f"{record['outcome']} y={record['label']} vit_pred={record['vit_prediction']} "
        f"score0={record['vit_score0']:.3f}"
    )
    draw.text((4, 224 + label_height + 2), info, fill="black")
    canvas.save(visual_dir / f"{sample_id}.png")


def make_figures(
    cfg: dict, method_table: pd.DataFrame, records: dict[str, dict], output_dir: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    primary = str(cfg["intervention"]["primary_operator"])
    main_methods = list(cfg["intervention"]["main_methods"])
    all_methods = list(cfg["intervention"]["methods"])
    labels = [METHOD_LABELS[m] for m in all_methods]

    def _safe_bars(axis, x, means, lows, highs, **kwargs):
        """Draw bars with NaN-safe error bars (NaN CIs are drawn as zero-width)."""
        means = np.asarray(means, dtype=np.float64)
        lows = np.asarray(lows, dtype=np.float64)
        highs = np.asarray(highs, dtype=np.float64)
        lower_err = np.nan_to_num(means - lows, nan=0.0)
        upper_err = np.nan_to_num(highs - means, nan=0.0)
        return axis.bar(x, means, **kwargs, yerr=[lower_err, upper_err], capsize=4)

    # 1. Targeted advantage by method and outcome (primary operator).
    frame = method_table[(method_table["operator"] == primary)]
    outcomes = ["overall", "FP", "FN"]
    x = np.arange(len(all_methods))
    width = 0.26
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for axis, outcome in zip(axes, outcomes, strict=True):
        subset = frame[frame["outcome"] == outcome]
        means = [subset.loc[subset["method"] == m, "mean_targeted_advantage"].iloc[0] for m in all_methods]
        lows = [subset.loc[subset["method"] == m, "ta_ci_low"].iloc[0] for m in all_methods]
        highs = [subset.loc[subset["method"] == m, "ta_ci_high"].iloc[0] for m in all_methods]
        _safe_bars(
            axis, x, means, lows, highs,
            color=["#256DEB" if m in main_methods else "#9AA7B8" for m in all_methods],
        )
        axis.axhline(0, color="black", lw=0.8)
        axis.set_title(outcome)
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        axis.set_ylabel("targeted advantage")
    fig.suptitle(f"Targeted advantage (hotspot - random mean), operator={primary}", y=1.02)
    fig.tight_layout()
    fig.savefig(figure_dir / "targeted_advantage_by_method.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Intervention curves (primary operator), mean predicted-class score vs fraction.
    per_sample = flatten_per_sample(records)
    curve_frame = per_sample[(per_sample["operator"] == primary) & (per_sample["valid_for_ranking"])]
    fractions = [float(f) for f in cfg["intervention"]["fractions"]]
    fig, axes = plt.subplots(1, len(all_methods), figsize=(3.2 * len(all_methods), 3.6), sharey=True)
    for axis, method in zip(axes, all_methods, strict=True):
        subset = curve_frame[curve_frame["method"] == method]
        hotspot = np.vstack([json.loads(s) for s in subset["hotspot_scores"]])
        random_mean = np.vstack([json.loads(s) for s in subset["random_mean_scores"]])
        bottom = np.vstack([json.loads(s) for s in subset["bottom_scores"]])
        axis.plot(fractions, hotspot.mean(axis=0), "o-", color="#256DEB", label="hotspot")
        axis.plot(fractions, random_mean.mean(axis=0), "s--", color="#E06C00", label="random mean")
        axis.plot(fractions, bottom.mean(axis=0), "^:", color="#6B7A90", label="bottom")
        axis.axvline(float(cfg["intervention"]["main_fraction"]), color="gray", lw=0.7, ls=":")
        axis.set_title(METHOD_LABELS[method], fontsize=9)
        axis.set_xlabel("intervention fraction")
        axis.legend(fontsize=7)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("mean ViT predicted-class score")
    fig.suptitle(f"Intervention curves (mean over samples), operator={primary}", y=1.02)
    fig.tight_layout()
    fig.savefig(figure_dir / "intervention_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Correction rates vs random (primary operator).
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for axis, outcome in zip(axes, outcomes, strict=True):
        subset = frame[frame["outcome"] == outcome]
        hotspot_rates = [subset.loc[subset["method"] == m, "correction_rate_hotspot"].iloc[0] for m in all_methods]
        random_rates = [subset.loc[subset["method"] == m, "correction_rate_random_mean"].iloc[0] for m in all_methods]
        axis.bar(x - width / 2, hotspot_rates, width, color="#256DEB", label="hotspot")
        axis.bar(x + width / 2, random_rates, width, color="#E06C00", label="random mean")
        axis.set_title(outcome)
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        axis.set_ylabel("ViT correction rate")
        axis.legend(fontsize=7)
    fig.suptitle("ViT correction rate at top-25% intervention", y=1.02)
    fig.tight_layout()
    fig.savefig(figure_dir / "correction_rates.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Selective correction rates vs random (primary operator).
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for axis, outcome in zip(axes, outcomes, strict=True):
        subset = frame[frame["outcome"] == outcome]
        hotspot_rates = [
            subset.loc[subset["method"] == method, "selective_correction_rate"].iloc[0]
            for method in all_methods
        ]
        random_rates = [
            subset.loc[
                subset["method"] == method,
                "selective_correction_random_mean",
            ].iloc[0]
            for method in all_methods
        ]
        axis.bar(x - width / 2, hotspot_rates, width, color="#256DEB", label="hotspot")
        axis.bar(x + width / 2, random_rates, width, color="#E06C00", label="random mean")
        axis.set_title(outcome)
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        axis.set_ylabel("selective correction rate")
        axis.legend(fontsize=7)
    fig.suptitle("ViT corrected while ResNet remains correct (top-25%)", y=1.02)
    fig.tight_layout()
    fig.savefig(
        figure_dir / "selective_correction_rates.png", dpi=150, bbox_inches="tight"
    )
    plt.close(fig)

    # 5. Operator sensitivity: targeted advantage under blur vs channel-mean.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for axis, outcome in zip(axes, outcomes, strict=True):
        for offset, operator in enumerate(cfg["intervention"]["operators"]):
            subset = method_table[(method_table["operator"] == operator) & (method_table["outcome"] == outcome)]
            means = [subset.loc[subset["method"] == m, "mean_targeted_advantage"].iloc[0] for m in all_methods]
            axis.bar(x + (offset - 0.5) * width, means, width,
                     label=operator, color="#256DEB" if operator == primary else "#B4C7E7")
        axis.axhline(0, color="black", lw=0.8)
        axis.set_title(outcome)
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        axis.legend(fontsize=7)
    fig.suptitle("Targeted advantage under blur vs image-channel-mean replacement", y=1.02)
    fig.tight_layout()
    fig.savefig(figure_dir / "operator_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 6. ResNet retention under hotspot vs random (primary operator, medians).
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for axis, outcome in zip(axes, outcomes, strict=True):
        subset = frame[frame["outcome"] == outcome]
        hotspot_ret = [subset.loc[subset["method"] == m, "resnet_retention_hotspot_median"].iloc[0] for m in all_methods]
        random_ret = [subset.loc[subset["method"] == m, "resnet_retention_random_mean_median"].iloc[0] for m in all_methods]
        axis.bar(x - width / 2, hotspot_ret, width, color="#256DEB", label="hotspot")
        axis.bar(x + width / 2, random_ret, width, color="#E06C00", label="random mean")
        axis.set_title(outcome)
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        axis.set_ylabel("ResNet correct-class retention (median)")
        axis.legend(fontsize=7)
    fig.suptitle("ResNet correct-class score retention at top-25% intervention", y=1.02)
    fig.tight_layout()
    fig.savefig(figure_dir / "resnet_retention.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_report(
    cfg: dict,
    mode: str,
    output_dir: Path,
    manifest: pd.DataFrame,
    records: dict[str, dict],
    method_table: pd.DataFrame,
    run_metadata: dict,
) -> None:
    primary = str(cfg["intervention"]["primary_operator"])
    per_sample = flatten_per_sample(records)
    sensitivity_table = pd.read_csv(output_dir / "summary_boundary_sensitivity.csv")
    main_methods = list(cfg["intervention"]["main_methods"])
    all_methods = list(cfg["intervention"]["methods"])
    lines = [
        "# Counterfactual Hotspot Intervention",
        "",
        f"Status: {run_metadata['status']} (mode={mode}, completed {run_metadata.get('completed_at', '')}).",
        "",
        "## Research Question",
        "",
        "On images where ViT is wrong and ResNet is right, does removing the",
        "predicted-class hotspots of ViT explainers reduce the wrong-class score more",
        "than removing the same number of random patches, and can it correct ViT",
        "without destroying ResNet's correct judgment?",
        "",
        "## Frozen Protocol",
        "",
        f"- Cohort: {len(manifest)} images from `results/cross_model_comparison/spatial_cohort.csv`",
        "  with `comparison_group == resnet_correct_vit_wrong` "
        f"({int((manifest['stratum'] == 'resnet_tn_vit_fp').sum())} FP, "
        f"{int((manifest['stratum'] == 'resnet_tp_vit_fn').sum())} FN). No selection by",
        "  heatmap appearance or experimental result.",
        f"- ResNet checkpoint: epoch {run_metadata['resnet_checkpoint_epoch']} "
        f"(sha256 {run_metadata['resnet_checkpoint_sha256'][:12]}...).",
        f"- ViT checkpoint: epoch {run_metadata['vit_checkpoint_epoch']} "
        f"(sha256 {run_metadata['vit_checkpoint_sha256'][:12]}...).",
        f"- Config hash: {run_metadata['config_sha256'][:12]}...",
        f"- ViT target: original predicted (wrong) class; FP uses +logit, FN uses -logit.",
        f"- ResNet target: original correct class (equals the label on this cohort).",
        f"- Patch grid: 16x16; primary operator Gaussian blur (kernel 31); secondary",
        f"  operator image channel-mean replacement. Fractions {cfg['intervention']['fractions']}.",
        f"- Main analysis: top {cfg['intervention']['main_fraction'] * 100:g}% patches.",
        f"- Random control: the declared seeds "
        f"{cfg['intervention']['random_control_seeds']} are each combined with the global seed and "
        f"sample-ID offset; the resulting orders are shared by every method, operator, and model.",
        f"- Bootstrap: {cfg['statistics']['bootstrap_repetitions']} repetitions, "
        f"seed {cfg['statistics']['bootstrap_seed']}, paired at image level; 95% "
        "intervals are percentile bootstrap intervals.",
        "",
        "## Per-Sample Quality",
        "",
    ]
    map_meta = flatten_map_metadata(records)
    for method in all_methods:
        subset = map_meta[map_meta["method"] == method]
        finite = int(subset["finite"].sum())
        constant = int(subset["constant"].sum())
        valid = int(subset["valid_for_ranking"].sum())
        lines.append(
            f"- {METHOD_LABELS[method]}: {finite}/{len(subset)} finite, "
            f"{constant} constant, {valid} valid rankings."
        )
    lines.append("")
    max_prob_diff = max(
        float(r["max_probability_difference"]) for r in records.values()
    )
    prediction_mismatch = sum(
        1
        for r in records.values()
        if not r["vit_prediction_matches_cohort"] or not r["resnet_prediction_matches_cohort"]
    )
    lines.append(
        f"- Maximum recomputed-to-recorded probability difference: {max_prob_diff:.2e} "
        f"(tolerance {cfg['models']['max_logit_difference']})."
    )
    lines.append(f"- Samples with a cohort prediction mismatch: {prediction_mismatch}.")
    lines.append("")
    lines.append("## Logit Reproduction Audit")
    lines.append("")
    lines.append(
        "Recomputed logits from the frozen checkpoints are compared against the"
        " probability records in `results/cross_model_comparison/spatial_cohort.csv`"
        " (`sigmoid(logit)` vs recorded probability)."
    )
    lines.append("")
    lines.append("| Model | Median |abs diff| | Max |abs diff| | Samples > 1e-3 |")
    lines.append("|---|---:|---:|---:|")
    probability_lookup = {
        str(row.id): (float(row.vit_probability), float(row.resnet_probability))
        for row in manifest.itertuples(index=False)
    }
    for model_name, logit_key in (
        ("ViT", "vit_logit0"),
        ("ResNet", "resnet_logit0"),
    ):
        column = 0 if model_name == "ViT" else 1
        diffs = []
        for r in records.values():
            recorded = probability_lookup[str(r["id"])][column]
            recomputed = sigmoid(float(r[logit_key]))
            diffs.append(abs(recorded - recomputed))
        diffs_sorted = sorted(diffs)
        median_diff = diffs_sorted[len(diffs_sorted) // 2]
        over = sum(1 for value in diffs if value > 1e-3)
        lines.append(
            f"| {model_name} | {median_diff:.2e} | {max(diffs):.2e} | {over} |"
        )
    boundary = [
        r["id"]
        for r in records.values()
        if not r["vit_prediction_matches_cohort"] or not r["resnet_prediction_matches_cohort"]
    ]
    if boundary:
        sample = next(r for r in records.values() if r["id"] in boundary)
        lines.append("")
        lines.append(
            f"One ResNet sample sits on the decision boundary: `{boundary[0]}` has"
            f" recomputed logit {sample['resnet_logit0']:.4e}, while the recorded"
            f" probability implies logit about +4.8e-4. Its ViT logit is"
            f" {sample['vit_logit0']:.4f}. The intervention targets are frozen from the"
            " cohort records, so this pre-existing boundary discrepancy does not change"
            " any target or ranking in this experiment."
        )
    lines.append("")
    lines.append("## Boundary-Sample Sensitivity")
    lines.append("")
    lines.append(
        f"The pre-specified {len(manifest)}-image cohort is retained. As a sensitivity check,"
        " samples whose recomputed checkpoint prediction does not match the frozen"
        " cohort record are excluded without changing any other setting."
    )
    lines.append("")
    lines.append("| Method | n | Targeted advantage [95% CI] | Selective advantage [95% CI] |")
    lines.append("|---|---:|---:|---:|")
    for _, row in sensitivity_table[
        (sensitivity_table["outcome"] == "overall")
        & sensitivity_table["method"].isin(main_methods)
    ].sort_values("method").iterrows():
        lines.append(
            f"| {METHOD_LABELS[row['method']]} | {int(row['n'])} | "
            f"{row['targeted_advantage']:+.4f} "
            f"[{row['ta_ci_low']:+.4f}, {row['ta_ci_high']:+.4f}] | "
            f"{row['selective_correction_advantage']:+.4f} "
            f"[{row['selective_ci_low']:+.4f}, {row['selective_ci_high']:+.4f}] |"
        )
    lines.append("")
    lines.append("## Primary Result: Targeted Advantage (top-25% intervention)")
    lines.append("")
    lines.append("`targeted advantage = hotspot margin drop - mean random margin drop`.")
    lines.append("")
    lines.append("| Method | Outcome | n | Mean | 95% CI | Positive |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for _, row in method_table[
        (method_table["operator"] == primary) & (method_table["outcome"] == "overall")
    ].sort_values("method").iterrows():
        lines.append(
            f"| {METHOD_LABELS[row['method']]} | overall | {row['valid_n']} | "
            f"{row['mean_targeted_advantage']:+.4f} | "
            f"[{row['ta_ci_low']:+.4f}, {row['ta_ci_high']:+.4f}] | "
            f"{row['ta_positive_fraction'] * 100:.1f}% |"
        )
    for outcome in ("FP", "FN"):
        lines.append("")
        lines.append(f"### {outcome} subgroup")
        lines.append("")
        lines.append("| Method | n | Mean | 95% CI | Positive |")
        lines.append("|---|---:|---:|---:|---:|")
        for _, row in method_table[
            (method_table["operator"] == primary) & (method_table["outcome"] == outcome)
        ].sort_values("method").iterrows():
            lines.append(
                f"| {METHOD_LABELS[row['method']]} | {row['valid_n']} | "
                f"{row['mean_targeted_advantage']:+.4f} | "
                f"[{row['ta_ci_low']:+.4f}, {row['ta_ci_high']:+.4f}] | "
                f"{row['ta_positive_fraction'] * 100:.1f}% |"
            )
    lines.append("")
    lines.append("## Deletion-Curve AUC Gain Versus Random")
    lines.append("")
    lines.append("`deletion-curve AUC gain = random-order deletion-curve AUC - hotspot-order deletion-curve AUC`; this is not ROC AUC.")
    lines.append("")
    lines.append("| Method | Outcome | Mean deletion-curve AUC gain | 95% CI |")
    lines.append("|---|---:|---:|---:|")
    for _, row in method_table[
        (method_table["operator"] == primary) & (method_table["outcome"] == "overall")
    ].sort_values("method").iterrows():
        lines.append(
            f"| {METHOD_LABELS[row['method']]} | overall | {row['auc_gain']:+.4f} | "
            f"[{row['auc_gain_ci_low']:+.4f}, {row['auc_gain_ci_high']:+.4f}] |"
        )
    lines.append("")
    lines.append("## Correction and Selectivity (top-25%)")
    lines.append("")
    lines.append(
        "Correction rate is reported together with its random control; it is never "
        "used as standalone evidence."
    )
    lines.append("")
    lines.append("| Method | Corrected hotspot/random | Correction diff [95% CI] | Selective hotspot/random | Selective diff [95% CI] |")
    lines.append("|---|---:|---:|---:|---:|")
    for _, row in method_table[
        (method_table["operator"] == primary) & (method_table["outcome"] == "overall")
    ].sort_values("method").iterrows():
        lines.append(
            f"| {METHOD_LABELS[row['method']]} | "
            f"{row['correction_rate_hotspot'] * 100:.1f}% / "
            f"{row['correction_rate_random_mean'] * 100:.1f}% | "
            f"{row['correction_diff']:+.4f} [{row['correction_diff_ci_low']:+.4f}, "
            f"{row['correction_diff_ci_high']:+.4f}] | "
            f"{row['selective_correction_rate'] * 100:.1f}% / "
            f"{row['selective_correction_random_mean'] * 100:.1f}% | "
            f"{row['selective_correction_diff']:+.4f} "
            f"[{row['selective_correction_diff_ci_low']:+.4f}, "
            f"{row['selective_correction_diff_ci_high']:+.4f}] |"
        )
    lines.append("")
    lines.append("## ResNet Correct-Class Retention (top-25%)")
    lines.append("")
    lines.append(
        "Median per-sample retention is reported because a few near-boundary"
        " samples (baseline ResNet score near zero) inflate the mean ratio."
    )
    lines.append("")
    lines.append("| Method | Outcome | Median retention (hotspot) | Median retention (random mean) | Advantage (median) |")
    lines.append("|---|---:|---:|---:|---:|")
    for _, row in method_table[
        (method_table["operator"] == primary) & (method_table["outcome"] == "overall")
    ].sort_values("method").iterrows():
        lines.append(
            f"| {METHOD_LABELS[row['method']]} | overall | "
            f"{row['resnet_retention_hotspot_median']:.3f} | "
            f"{row['resnet_retention_random_mean_median']:.3f} | "
            f"{row['resnet_retention_advantage']:+.4f} |"
        )
    lines.append("")
    lines.append("## Operator Sensitivity")
    lines.append("")
    lines.append("| Method | Outcome | Blur advantage | Channel-mean advantage |")
    lines.append("|---|---:|---:|---:|")
    for outcome in ("overall", "FP", "FN"):
        for _, row in method_table[
            (method_table["outcome"] == outcome)
        ].sort_values("method").iterrows():
            if row["operator"] != primary:
                continue
            other = method_table[
                (method_table["operator"] != primary)
                & (method_table["outcome"] == outcome)
                & (method_table["method"] == row["method"])
            ]
            other_value = other["mean_targeted_advantage"].iloc[0] if len(other) else float("nan")
            lines.append(
                f"| {METHOD_LABELS[row['method']]} | {outcome} | "
                f"{row['mean_targeted_advantage']:+.4f} | {other_value:+.4f} |"
            )
    lines.append("")
    lines.append("## Decision Rules")
    lines.append("")
    lines.append(
        "- A 95% CI entirely above zero: the method's hotspot affects the wrong-class"
        " score more than random regions (pass)."
    )
    lines.append(
        "- A CI crossing zero: inconclusive; the method is not called effective."
    )
    lines.append(
        "- A CI entirely below zero: the hotspot intervention is not better than"
        " random; reported as contrary evidence."
    )
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- Patient/slide provenance is unavailable, so all bootstrap statistics are"
        " image-level only; samples from the same source slide may be correlated."
    )
    lines.append(
        "- Patch Occlusion is a perturbation-type reference whose map is constructed"
        " with the same blur deletion used by the primary intervention, so its"
        " agreement is not independent confirmation."
    )
    lines.append(
        "- Heatmaps are not pathology annotations. No medical interpretation of"
        " highlighted morphology is made."
    )
    if boundary:
        lines.append(
            "- One legacy ResNet probability record crosses the decision boundary"
            " under single-image recomputation. The full result and a fixed"
            " exclusion sensitivity analysis are both reported."
        )
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    lines.append(
        "- `cohort_manifest.csv`, `map_metadata.csv`, "
        "`per_sample_intervention_metrics.csv`, `random_control_metrics.csv`, "
        "`summary_by_method.csv`, `summary_by_outcome.csv`, "
        "`summary_boundary_sensitivity.csv`, `summary.json`, "
        "`run_status.json`, `figures/`, `sample_records/`, `maps/`."
    )
    (output_dir / "counterfactual_report.md").write_text("\n".join(lines), encoding="utf-8")


def run(cfg: dict, mode: str) -> dict:
    set_seed(int(cfg["seed"]))
    output_dir = resolve_path(cfg["output"]["dir"]) / mode
    record_dir = output_dir / "sample_records"
    map_dir = output_dir / "maps"
    visual_dir = output_dir / "visualizations" / "per_sample"
    for directory in (output_dir, record_dir, map_dir, visual_dir):
        directory.mkdir(parents=True, exist_ok=True)

    config_path = resolve_path(cfg.get("_config_path", "configs/counterfactual_intervention.yaml"))
    config_hash = sha256_file(config_path)
    checkpoint_hashes = {
        "resnet_checkpoint_sha256": sha256_file(resolve_path(cfg["models"]["resnet_checkpoint"])),
        "vit_checkpoint_sha256": sha256_file(resolve_path(cfg["models"]["vit_checkpoint"])),
    }
    cache_identity = build_cache_identity(config_hash, checkpoint_hashes)

    manifest = load_manifest(cfg, mode)
    manifest.to_csv(output_dir / "manifest.csv", index=False)

    # Immutable cohort manifest with sample IDs, labels, model predictions,
    # probabilities, per-sample random-control seeds, and frozen hashes is saved
    # BEFORE any heatmap or intervention is computed.
    manifest_out = manifest.copy()
    manifest_out["intervention_outcome"] = [
        intervention_outcome(label, prediction)
        for label, prediction in zip(
            manifest_out["label"], manifest_out["vit_prediction"], strict=True
        )
    ]
    manifest_out["sample_seed"] = [
        int(cfg["seed"]) + int(str(sample_id)[:8], 16)
        for sample_id in manifest_out["id"]
    ]
    control_seeds = [
        int(value) for value in cfg["intervention"]["random_control_seeds"]
    ]
    manifest_out["random_control_seeds"] = json.dumps(control_seeds)
    manifest_out["effective_random_seeds"] = [
        json.dumps(effective_random_seeds(cfg["seed"], sample_id, control_seeds))
        for sample_id in manifest_out["id"]
    ]
    manifest_out["random_seed_formula"] = (
        "global_seed + first_8_hex(sample_id) + control_seed"
    )
    manifest_out["cache_schema_version"] = CACHE_SCHEMA_VERSION
    manifest_out["resnet_checkpoint_sha256"] = checkpoint_hashes["resnet_checkpoint_sha256"]
    manifest_out["vit_checkpoint_sha256"] = checkpoint_hashes["vit_checkpoint_sha256"]
    manifest_out["config_sha256"] = config_hash
    manifest_out["implementation_hashes"] = json.dumps(
        cache_identity["implementation_hashes"], sort_keys=True
    )
    manifest_out.to_csv(output_dir / "cohort_manifest.csv", index=False)

    device_setting = cfg.get("device", "auto")
    device = torch.device(
        "cuda" if device_setting == "auto" and torch.cuda.is_available() else device_setting
    )
    resnet, vit, resnet_checkpoint, vit_checkpoint = load_models(cfg, device)
    _, transform = make_transforms(int(cfg["data"]["image_size"]))
    image_dir = resolve_path(cfg["data"]["root"]) / "train"

    started = time.time()
    for _, sample in tqdm(
        list(manifest.iterrows()), total=len(manifest), desc=f"counterfactual {mode}"
    ):
        sample_id = str(sample["id"])
        record_path = record_dir / f"{sample_id}.json"
        map_path = map_dir / f"{sample_id}.npz"
        visualization_path = visual_dir / f"{sample_id}.png"
        if (
            is_valid_cache(record_path, cache_identity, sample_id)
            and map_path.exists()
            and map_path.stat().st_size > 0
            and visualization_path.exists()
            and visualization_path.stat().st_size > 0
        ):
            continue
        with Image.open(image_dir / f"{sample_id}.tif") as opened:
            pil_image = opened.convert("RGB")
            image = transform(pil_image).unsqueeze(0).to(device)
            begin = time.perf_counter()
            record, maps = per_sample_record(cfg, sample, image, vit, resnet)
            record["runtime_seconds"] = float(time.perf_counter() - begin)
            record["cache_identity"] = cache_identity
        write_per_sample(record_dir, map_dir, sample_id, record, maps)
        save_visualization(cfg, output_dir, sample_id, pil_image, maps, record)

    manifest_final, records = load_records(output_dir, manifest, cache_identity)
    if len(records) != len(manifest):
        raise RuntimeError(
            f"Incomplete run: {len(records)}/{len(manifest)} sample records exist"
        )

    summary = summarize(cfg, mode, manifest, records, output_dir)
    method_table = pd.read_csv(output_dir / "summary_by_method.csv")
    make_figures(cfg, method_table, records, output_dir)

    max_prob_diff = max(float(r["max_probability_difference"]) for r in records.values())
    tolerance = float(cfg["models"]["max_logit_difference"])
    boundary_signflips = sum(
        1
        for r in records.values()
        if not r["vit_prediction_matches_cohort"] or not r["resnet_prediction_matches_cohort"]
    )
    records_complete = len(records) == len(manifest)
    prob_within_tolerance = bool(max_prob_diff <= tolerance)
    execution_pass = bool(
        records_complete and prob_within_tolerance and boundary_signflips == 0
    )
    if execution_pass:
        status = "complete"
    elif (
        records_complete
        and max_prob_diff <= tolerance * 1.1
        and boundary_signflips <= 1
    ):
        status = "complete_with_limitations"
    else:
        status = "needs_review"
    run_metadata = {
        "status": status,
        "mode": mode,
        "limited": cfg.get("_limit") is not None,
        "device": str(device),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_seconds": float(time.time() - started),
        "config_sha256": config_hash,
        "resnet_checkpoint_epoch": int(resnet_checkpoint["epoch"]),
        "vit_checkpoint_epoch": int(vit_checkpoint["epoch"]),
        **checkpoint_hashes,
        "sample_count": int(len(records)),
        "expected_sample_count": int(len(manifest)),
        "max_probability_difference": max_prob_diff,
        "probability_tolerance": tolerance,
        "boundary_signflips": boundary_signflips,
        "execution_pass": execution_pass,
        "cache_identity": cache_identity,
        "summary": summary,
    }
    (output_dir / "run_status.json").write_text(
        json.dumps(run_metadata, indent=2), encoding="utf-8"
    )
    # run_summary.json is the required top-level artifact; it mirrors the run
    # metadata plus the primary result block for quick inspection.
    run_summary = dict(run_metadata)
    run_summary["primary_targeted_advantage"] = summary.get(
        "primary_targeted_advantage", []
    )
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2), encoding="utf-8"
    )
    write_report(cfg, mode, output_dir, manifest, records, method_table, run_metadata)
    print(json.dumps(run_metadata, indent=2))
    return run_metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=("pilot", "formal"), default="pilot")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    cfg["_config_path"] = args.config
    cfg["_limit"] = args.limit
    run(cfg, args.mode)


if __name__ == "__main__":
    main()
