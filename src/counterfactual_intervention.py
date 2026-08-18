"""Reusable primitives for the predicted-class hotspot counterfactual study.

Stage 4b asks: on images where ViT is wrong and ResNet is right, does removing
the predicted-class hotspots identified by ViT explainers reduce the wrong-class
score more than removing the same number of random patches, and can it correct
ViT without destroying ResNet's correct judgment?

Protocol invariants (enforced by the runner and tests):
- The cohort is exactly the `resnet_correct_vit_wrong` group of the predeclared
  spatial cohort (75 resnet_tn_vit_fp + 78 resnet_tp_vit_fn). No re-selection by
  heatmap appearance or experimental outcome is permitted.
- The ViT target is the ORIGINAL predicted class. FP uses +logit and FN uses
  -logit. The target never changes, even if the prediction flips.
- Heatmaps are generated once on the original image; intervention rankings are
  fixed afterwards.
- All methods, controls, and models use the same patch grid, the same patch
  counts, the same preprocessing, and the same batching.
- Constant maps are recorded and excluded from ranking metrics; they are never
  assigned an arbitrary order.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch

from metrics import trapezoid_integral
from vit_diagnostics import bootstrap_ci


OUTCOME_ORDER = ("FP", "FN")


def select_resnet_correct_vit_wrong(cohort: pd.DataFrame) -> pd.DataFrame:
    """Keep exactly the fixed ResNet-correct/ViT-wrong group without re-filtering."""
    required = {
        "id",
        "label",
        "resnet_prediction",
        "vit_prediction",
        "stratum",
        "comparison_group",
    }
    missing = required.difference(cohort.columns)
    if missing:
        raise ValueError(f"Cohort is missing columns: {sorted(missing)}")
    if cohort["id"].duplicated().any():
        raise ValueError("Source cohort contains duplicate image IDs")
    selected = cohort[cohort["comparison_group"] == "resnet_correct_vit_wrong"].copy()
    if len(selected) == 0:
        raise RuntimeError("No resnet_correct_vit_wrong samples found in the cohort")
    allowed_strata = {"resnet_tn_vit_fp", "resnet_tp_vit_fn"}
    unknown = set(selected["stratum"].unique()).difference(allowed_strata)
    if unknown:
        raise RuntimeError(f"Unexpected strata in the fixed cohort: {sorted(unknown)}")
    if not bool((selected["resnet_prediction"] == selected["label"]).all()):
        raise RuntimeError("ResNet is not correct on every selected image")
    if not bool((selected["vit_prediction"] != selected["label"]).all()):
        raise RuntimeError("ViT is not wrong on every selected image")
    return selected.reset_index(drop=True)


def intervention_outcome(label: int, vit_prediction: int) -> str:
    """Return FP (label 0, ViT predicts 1) or FN (label 1, ViT predicts 0)."""
    label = int(label)
    prediction = int(vit_prediction)
    if label == 0 and prediction == 1:
        return "FP"
    if label == 1 and prediction == 0:
        return "FN"
    raise ValueError(
        f"Sample is not ViT-wrong: label={label}, vit_prediction={prediction}"
    )


def binary_target_score(logits: torch.Tensor, target_class: int) -> torch.Tensor:
    """Return the class score for one binary logit.

    Class 1 score is +logit, class 0 score is -logit. The sign policy is the
    same as `_binary_target` in vit_interpretability and never changes after
    intervention.
    """
    sign = 1.0 if int(target_class) == 1 else -1.0
    return sign * logits.reshape(-1)


def select_balanced_pilot(
    cohort: pd.DataFrame,
    samples_per_outcome: int,
    seed: int,
) -> pd.DataFrame:
    """Draw a fixed balanced FP/FN technical pilot without inspecting maps."""
    selected = cohort.copy()
    selected["intervention_outcome"] = [
        intervention_outcome(label, prediction)
        for label, prediction in zip(
            selected["label"], selected["vit_prediction"], strict=True
        )
    ]
    groups = []
    for offset, outcome in enumerate(OUTCOME_ORDER):
        candidates = selected[selected["intervention_outcome"] == outcome]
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
    result["intervention_outcome"] = pd.Categorical(
        result["intervention_outcome"], OUTCOME_ORDER, ordered=True
    )
    return result.sort_values(["intervention_outcome", "id"]).reset_index(drop=True)


def patch_coordinates(height: int, width: int, patch_size: int) -> list[tuple[int, int]]:
    """Return the (y, x) origins of the common patch grid, row-major."""
    if height % patch_size or width % patch_size:
        raise ValueError("Image dimensions must be divisible by patch_size")
    return [
        (y, x)
        for y in range(0, height, patch_size)
        for x in range(0, width, patch_size)
    ]


def effective_random_seeds(
    global_seed: int,
    sample_id: str,
    control_seeds: Sequence[int],
) -> list[int]:
    """Combine every declared control seed with a deterministic sample offset."""
    seeds = [int(value) for value in control_seeds]
    if not seeds:
        raise ValueError("At least one random-control seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Random-control seeds must be unique")
    try:
        sample_offset = int(str(sample_id)[:8], 16)
    except ValueError as exc:
        raise ValueError("Sample IDs must begin with eight hexadecimal characters") from exc
    return [int(global_seed) + sample_offset + seed for seed in seeds]


def sample_random_orders(
    patch_count: int, seeds: Sequence[int]
) -> list[np.ndarray]:
    """Return one independently seeded permutation for every declared seed."""
    return [
        np.random.default_rng(int(seed)).permutation(int(patch_count))
        for seed in seeds
    ]


def make_method_orders(
    values: np.ndarray, random_orders: Sequence[np.ndarray]
) -> dict[str, np.ndarray]:
    """Build hotspot, bottom, and shared random orders from one relevance map.

    Hotspot removes the highest-valued patches first; bottom removes the
    lowest-valued patches first. The random orders are identical across methods.
    """
    flat = np.asarray(values, dtype=np.float64).ravel()
    orders: dict[str, np.ndarray] = {
        "hotspot": np.argsort(-flat, kind="stable"),
        "bottom": np.argsort(flat, kind="stable"),
    }
    for index, order in enumerate(random_orders):
        if len(order) != flat.size:
            raise ValueError("Random order does not match the patch grid")
        orders[f"random_{index}"] = np.asarray(order, dtype=np.int64)
    return orders


def image_channel_mean_baseline(image: torch.Tensor) -> torch.Tensor:
    """Return the per-channel spatial mean of the image as a replacement tensor."""
    return image.mean(dim=(2, 3), keepdim=True).expand_as(image)


def build_intervention_variants(
    image: torch.Tensor,
    baseline: torch.Tensor,
    orders: dict[str, np.ndarray],
    coordinates: Sequence[tuple[int, int]],
    fractions: Sequence[float],
    patch_size: int,
) -> list[tuple[str, float, torch.Tensor]]:
    """Create one blurred/replaced variant per (order, fraction) pair.

    The same baseline and the same patch counts are used for every order, so all
    methods and controls are compared under identical intervention conditions.
    """
    if image.ndim == 3:
        image = image.unsqueeze(0)
    variants: list[tuple[str, float, torch.Tensor]] = []
    for order_name, order in orders.items():
        for fraction in fractions:
            changed = image.clone()
            count = int(round(float(fraction) * len(coordinates)))
            if count > len(coordinates):
                raise ValueError("Intervention count exceeds the patch grid")
            for coordinate_index in order[:count]:
                y, x = coordinates[int(coordinate_index)]
                changed[0, :, y : y + patch_size, x : x + patch_size] = baseline[
                    0, :, y : y + patch_size, x : x + patch_size
                ]
            variants.append((order_name, float(fraction), changed))
    return variants


def evaluate_variants(
    vit: torch.nn.Module,
    resnet: torch.nn.Module,
    variants: Sequence[tuple[str, float, torch.Tensor]],
    vit_target_class: int,
    resnet_target_class: int,
    batch_size: int,
) -> dict[tuple[str, float], dict[str, float]]:
    """Score every variant with both models under fixed class targets.

    Returns {(order_name, fraction): {"vit_score", "vit_logit", "resnet_score",
    "resnet_logit"}}. The prediction used for correction is the raw ViT logit
    sign after intervention; the target scores never change.
    """
    batch = []
    batch_keys = []
    results: dict[tuple[str, float], dict[str, float]] = {}
    vit.eval()
    resnet.eval()
    with torch.no_grad():
        for name, fraction, tensor in variants:
            key = (name, float(fraction))
            batch.append(tensor)
            batch_keys.append(key)
            if len(batch) >= int(batch_size):
                _score_batch(
                    vit, resnet, batch, batch_keys, vit_target_class,
                    resnet_target_class, results,
                )
                batch, batch_keys = [], []
        if batch:
            _score_batch(
                vit, resnet, batch, batch_keys, vit_target_class,
                resnet_target_class, results,
            )
    return results


def _score_batch(
    vit: torch.nn.Module,
    resnet: torch.nn.Module,
    batch: list[torch.Tensor],
    batch_keys: list[tuple[str, float]],
    vit_target_class: int,
    resnet_target_class: int,
    results: dict[tuple[str, float], dict[str, float]],
) -> None:
    tensors = torch.cat(batch, dim=0)
    vit_logits = vit(tensors).reshape(-1)
    resnet_logits = resnet(tensors).reshape(-1)
    vit_scores = binary_target_score(vit_logits, vit_target_class)
    resnet_scores = binary_target_score(resnet_logits, resnet_target_class)
    for key, vit_score, vit_logit, resnet_score, resnet_logit in zip(
        batch_keys,
        vit_scores.tolist(),
        vit_logits.tolist(),
        resnet_scores.tolist(),
        resnet_logits.tolist(),
        strict=True,
    ):
        results[key] = {
            "vit_score": float(vit_score),
            "vit_logit": float(vit_logit),
            "resnet_score": float(resnet_score),
            "resnet_logit": float(resnet_logit),
        }


def curve_auc(scores: Sequence[float], fractions: Sequence[float]) -> float:
    """AUC of the class-score curve over intervention fractions."""
    return trapezoid_integral(list(scores), list(fractions))


def margin_drop(score_before: float, score_after: float) -> float:
    """How much of the fixed target-class score the intervention removed."""
    return float(score_before) - float(score_after)


def prediction_after(logit: float) -> int:
    """Binary prediction from the single ViT logit (logit >= 0 -> class 1)."""
    return int(1 if float(logit) >= 0.0 else 0)


def corrected_after(logit: float, label: int) -> bool:
    return prediction_after(logit) == int(label)


def retention(score_before: float, score_after: float) -> float:
    """Fraction of the correct-class score retained, clipped below at zero."""
    if not np.isfinite(score_before) or not np.isfinite(score_after):
        return float("nan")
    if abs(float(score_before)) <= 1e-12:
        return 0.0
    return float(max(0.0, float(score_after) / float(score_before)))


def summarize_paired(
    differences: Iterable[float],
    repetitions: int,
    seed: int,
    metric: str = "mean",
) -> dict[str, float]:
    """Mean/median, 95% paired bootstrap CI, and two-sided bootstrap p-value.

    The bootstrap resamples whole images (paired within sample), which is the
    only independence level available because patient/slide provenance is
    unavailable. `metric` selects the estimator: "mean" (default) or "median"
    (robust to near-boundary samples).
    """
    values = np.asarray(list(differences), dtype=np.float64)
    if len(values) == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "median": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "bootstrap_p": float("nan"),
            "positive_fraction": float("nan"),
        }
    estimator = np.median if metric == "median" else np.mean
    estimate = float(estimator(values))
    ci_low, ci_high = bootstrap_ci(
        values,
        np.zeros(len(values)),
        metric=lambda first, _second: float(estimator(first)),
        repetitions=int(repetitions),
        seed=int(seed),
    )
    rng = np.random.default_rng(int(seed))
    replicate_estimates = np.empty(int(repetitions), dtype=np.float64)
    for repeat in range(int(repetitions)):
        indexes = rng.integers(0, len(values), size=len(values))
        replicate_estimates[repeat] = float(estimator(values[indexes]))
    if estimate > 0:
        pvalue = 2.0 * float(np.mean(replicate_estimates <= 0.0))
    elif estimate < 0:
        pvalue = 2.0 * float(np.mean(replicate_estimates >= 0.0))
    else:
        pvalue = 1.0
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "estimate": estimate,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "bootstrap_p": float(min(pvalue, 1.0)),
        "positive_fraction": float(np.mean(values > 0)),
    }


def holm_adjust(pvalues: Sequence[float]) -> np.ndarray:
    """Holm step-down adjustment for a family of bootstrap p-values."""
    from vit_interpretability import holm_adjusted_pvalues

    return holm_adjusted_pvalues(pvalues)
