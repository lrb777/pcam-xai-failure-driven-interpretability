"""Reusable primitives for matched ResNet/ViT interpretability comparisons."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr

from metrics import trapezoid_integral
from vit_interpretability import (
    AttentionCapture,
    _binary_target,
    _blurred_baseline,
    _target_probability,
    normalize_map,
)


STRATUM_ORDER = (
    "both_tn",
    "resnet_tn_vit_fp",
    "resnet_fp_vit_tn",
    "both_fp",
    "both_fn",
    "resnet_fn_vit_tp",
    "resnet_tp_vit_fn",
    "both_tp",
)


def reset_module_parameters(module: torch.nn.Module) -> None:
    """Reset a module tree, including MultiheadAttention's non-child QKV weights."""
    for child in module.modules():
        if isinstance(child, torch.nn.MultiheadAttention):
            child._reset_parameters()
        elif len(list(child.children())) == 0 and hasattr(child, "reset_parameters"):
            child.reset_parameters()


def prediction_stratum(label: int, resnet_prediction: int, vit_prediction: int) -> str:
    key = (int(label), int(resnet_prediction), int(vit_prediction))
    names = {
        (0, 0, 0): "both_tn",
        (0, 0, 1): "resnet_tn_vit_fp",
        (0, 1, 0): "resnet_fp_vit_tn",
        (0, 1, 1): "both_fp",
        (1, 0, 0): "both_fn",
        (1, 0, 1): "resnet_fn_vit_tp",
        (1, 1, 0): "resnet_tp_vit_fn",
        (1, 1, 1): "both_tp",
    }
    if key not in names:
        raise ValueError(f"Invalid binary prediction tuple: {key}")
    return names[key]


def comparison_group(stratum: str) -> str:
    if stratum in {"both_tp", "both_tn"}:
        return "both_correct"
    if stratum in {"both_fp", "both_fn"}:
        return "both_wrong"
    if stratum in {"resnet_tn_vit_fp", "resnet_tp_vit_fn"}:
        return "resnet_correct_vit_wrong"
    if stratum in {"resnet_fp_vit_tn", "resnet_fn_vit_tp"}:
        return "vit_correct_resnet_wrong"
    raise ValueError(f"Unknown stratum: {stratum}")


def merge_checkpoint_predictions(
    resnet: pd.DataFrame, vit: pd.DataFrame
) -> pd.DataFrame:
    required = {"id", "label", "probability", "prediction"}
    for name, frame in (("resnet", resnet), ("vit", vit)):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{name} predictions are missing columns: {sorted(missing)}")
        if frame["id"].duplicated().any():
            raise ValueError(f"{name} predictions contain duplicate IDs")

    merged = resnet[list(required)].rename(
        columns={
            "probability": "resnet_probability",
            "prediction": "resnet_prediction",
        }
    ).merge(
        vit[list(required)].rename(
            columns={
                "probability": "vit_probability",
                "prediction": "vit_prediction",
                "label": "vit_label",
            }
        ),
        on="id",
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(resnet) or len(merged) != len(vit):
        raise ValueError("Prediction files do not contain the same image IDs")
    if not np.array_equal(merged["label"], merged["vit_label"]):
        raise ValueError("Prediction files disagree on labels")
    merged = merged.drop(columns="vit_label")
    merged["stratum"] = [
        prediction_stratum(y, r, v)
        for y, r, v in zip(
            merged["label"],
            merged["resnet_prediction"],
            merged["vit_prediction"],
            strict=True,
        )
    ]
    merged["comparison_group"] = merged["stratum"].map(comparison_group)
    return merged


def select_cross_model_cohort(
    merged: pd.DataFrame,
    correct_controls_per_label: int,
    seed: int,
) -> pd.DataFrame:
    """Keep every disagreement/shared error and fixed-seed correct controls."""
    informative = merged[merged["comparison_group"] != "both_correct"].copy()
    controls = []
    for offset, stratum in enumerate(("both_tn", "both_tp")):
        group = merged[merged["stratum"] == stratum]
        count = min(int(correct_controls_per_label), len(group))
        controls.append(group.sample(n=count, random_state=int(seed) + offset))
    selected = pd.concat([informative, *controls], ignore_index=True)
    selected["selection_reason"] = np.where(
        selected["comparison_group"] == "both_correct",
        "fixed_seed_correct_control",
        "all_informative_cases",
    )
    order = {name: index for index, name in enumerate(STRATUM_ORDER)}
    selected["_order"] = selected["stratum"].map(order)
    selected = selected.sort_values(["_order", "id"]).drop(columns="_order")
    if selected["id"].duplicated().any():
        raise RuntimeError("Cross-model cohort contains duplicate IDs")
    return selected.reset_index(drop=True)


def resnet_gradcam_map(
    model: torch.nn.Module,
    image: torch.Tensor,
    target_label: int,
    target_layer: torch.nn.Module | None = None,
    output_grid: int = 14,
) -> tuple[np.ndarray, float]:
    """Compute class-targeted Grad-CAM from a ResNet convolutional layer."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.shape[0] != 1:
        raise ValueError("resnet_gradcam_map expects exactly one image")
    layer = model.layer4[-1].conv3 if target_layer is None else target_layer
    captured: dict[str, torch.Tensor] = {}

    def hook(_module, _inputs, output):
        captured["activation"] = output

    handle = layer.register_forward_hook(hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        logits = model(image)
        activation = captured.get("activation")
        if activation is None:
            raise RuntimeError("Grad-CAM target layer did not run")
        score = _binary_target(logits, int(target_label)).sum()
        gradient = torch.autograd.grad(score, activation, retain_graph=False)[0]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activation).sum(dim=1, keepdim=True).clamp(min=0)
        cam = F.interpolate(
            cam,
            size=(int(output_grid), int(output_grid)),
            mode="bilinear",
            align_corners=False,
        )[0, 0]
        return normalize_map(cam.detach().cpu().numpy()), float(logits[0, 0].detach().cpu())
    finally:
        handle.remove()


def _rollout(attentions: Sequence[torch.Tensor]) -> torch.Tensor:
    if not attentions:
        raise RuntimeError("No attention tensors were captured")
    token_count = attentions[0].shape[-1]
    result = torch.eye(token_count, device=attentions[0].device)
    identity = torch.eye(token_count, device=attentions[0].device)
    for attention in attentions:
        averaged = attention.mean(dim=1)[0]
        augmented = averaged + identity
        augmented = augmented / augmented.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        result = augmented @ result
    return result


def vit_rollout_map(
    model: torch.nn.Module, image: torch.Tensor
) -> tuple[np.ndarray, float]:
    """Compute target-independent attention rollout using graph-faithful QKV."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    model.eval()
    with torch.no_grad(), AttentionCapture(model) as capture:
        logits = model(image)
        attentions = [bucket[0] for bucket in capture.attentions]
        rollout = _rollout(attentions)
    patch_count = rollout.shape[-1] - 1
    grid = int(round(float(patch_count) ** 0.5))
    values = rollout[0, 1:].detach().cpu().numpy().reshape(grid, grid)
    return normalize_map(values), float(logits[0, 0].detach().cpu())


def vit_transformer_attribution_map(
    model: torch.nn.Module,
    image: torch.Tensor,
    target_label: int,
) -> tuple[np.ndarray, float]:
    """Compute gradient-weighted attention rollout without silent fallbacks."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    model.eval()
    model.zero_grad(set_to_none=True)
    with AttentionCapture(model) as capture:
        logits = model(image)
        attentions = [bucket[0] for bucket in capture.attentions]
        score = _binary_target(logits, int(target_label)).sum()
        gradients = torch.autograd.grad(score, attentions, retain_graph=False)
        weighted = [
            (attention * gradient.clamp(min=0)).clamp(min=0)
            for attention, gradient in zip(attentions, gradients, strict=True)
        ]
        rollout = _rollout(weighted)
    patch_count = rollout.shape[-1] - 1
    grid = int(round(float(patch_count) ** 0.5))
    values = rollout[0, 1:].detach().cpu().numpy().reshape(grid, grid)
    return normalize_map(values), float(logits[0, 0].detach().cpu())


def center_overlap_weights(height: int, width: int) -> np.ndarray:
    """Return cell-area overlap with PCam's central one-third label region."""
    y_edges = np.linspace(0.0, 1.0, int(height) + 1)
    x_edges = np.linspace(0.0, 1.0, int(width) + 1)
    weights = np.zeros((int(height), int(width)), dtype=np.float32)
    for y in range(int(height)):
        y_overlap = max(0.0, min(y_edges[y + 1], 2 / 3) - max(y_edges[y], 1 / 3))
        for x in range(int(width)):
            x_overlap = max(0.0, min(x_edges[x + 1], 2 / 3) - max(x_edges[x], 1 / 3))
            cell_area = (y_edges[y + 1] - y_edges[y]) * (x_edges[x + 1] - x_edges[x])
            weights[y, x] = float((y_overlap * x_overlap) / cell_area)
    return weights


def center_mass_fraction(values: np.ndarray) -> float:
    relevance = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    total = float(relevance.sum())
    if total <= 1e-12:
        return 0.0
    overlap = center_overlap_weights(*relevance.shape)
    return float((relevance * overlap).sum() / total)


def map_rank_correlation(first: np.ndarray, second: np.ndarray) -> float:
    a = np.asarray(first, dtype=np.float64).ravel()
    b = np.asarray(second, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError("Explanation maps must have the same number of cells")
    if np.ptp(a) <= 1e-12 or np.ptp(b) <= 1e-12:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def topk_iou(first: np.ndarray, second: np.ndarray, fraction: float = 0.2) -> float:
    a = np.asarray(first).ravel()
    b = np.asarray(second).ravel()
    if a.size != b.size:
        raise ValueError("Explanation maps must have the same number of cells")
    count = max(1, int(round(float(fraction) * a.size)))
    a_top = set(np.argsort(-a, kind="stable")[:count].tolist())
    b_top = set(np.argsort(-b, kind="stable")[:count].tolist())
    return float(len(a_top & b_top) / len(a_top | b_top))


def _center_first_order(height: int, width: int) -> np.ndarray:
    coordinates = np.asarray(
        [((y + 0.5) / height, (x + 0.5) / width) for y in range(height) for x in range(width)]
    )
    distances = np.square(coordinates - 0.5).sum(axis=1)
    return np.argsort(distances, kind="stable")


def deletion_benchmark(
    model: torch.nn.Module,
    image: torch.Tensor,
    relevance_maps: Mapping[str, np.ndarray],
    patch_size: int,
    target_label: int,
    fractions: Sequence[float],
    seed: int,
    blur_kernel: int = 31,
    batch_size: int = 16,
) -> list[dict[str, object]]:
    """Evaluate attribution, shared-random, and center-first deletion orders."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    _, _, height, width = image.shape
    grid_height = height // int(patch_size)
    grid_width = width // int(patch_size)
    if height % int(patch_size) or width % int(patch_size):
        raise ValueError("Image dimensions must be divisible by patch_size")
    coordinates = [
        (y, x)
        for y in range(0, height, int(patch_size))
        for x in range(0, width, int(patch_size))
    ]
    orders: dict[str, np.ndarray] = {}
    for name, relevance in relevance_maps.items():
        values = np.asarray(relevance)
        if values.size != len(coordinates):
            raise ValueError(f"{name} does not match the common deletion grid")
        orders[name] = np.argsort(-values.ravel(), kind="stable")
    orders["random"] = np.random.default_rng(int(seed)).permutation(len(coordinates))
    orders["center_first"] = _center_first_order(grid_height, grid_width)

    baseline = _blurred_baseline(image, int(blur_kernel))
    variants, keys = [], []
    for method, order in orders.items():
        for fraction in fractions:
            changed = image.clone()
            count = int(round(float(fraction) * len(coordinates)))
            for coordinate_index in order[:count]:
                y, x = coordinates[int(coordinate_index)]
                changed[0, :, y : y + patch_size, x : x + patch_size] = baseline[
                    0, :, y : y + patch_size, x : x + patch_size
                ]
            variants.append(changed)
            keys.append((method, float(fraction)))

    scores = []
    model.eval()
    with torch.no_grad():
        all_variants = torch.cat(variants, dim=0)
        for start in range(0, len(all_variants), int(batch_size)):
            logits = model(all_variants[start : start + int(batch_size)])
            scores.extend(_target_probability(logits, int(target_label)).cpu().tolist())

    grouped: dict[str, list[tuple[float, float]]] = {name: [] for name in orders}
    for (method, fraction), score in zip(keys, scores, strict=True):
        grouped[method].append((fraction, float(score)))
    random_auc = trapezoid_integral(
        [score for _fraction, score in grouped["random"]],
        [fraction for fraction, _score in grouped["random"]],
    )
    rows = []
    for method, points in grouped.items():
        fraction_values = np.asarray([point[0] for point in points], dtype=np.float64)
        score_values = np.asarray([point[1] for point in points], dtype=np.float64)
        auc = trapezoid_integral(score_values, fraction_values)
        row: dict[str, object] = {
            "method": method,
            "fractions": fraction_values.tolist(),
            "scores": score_values.tolist(),
            "deletion_auc": auc,
            "random_auc": random_auc,
            "faithfulness_gain": random_auc - auc,
        }
        for requested in (0.1, 0.25):
            nearest = int(np.argmin(np.abs(fraction_values - requested)))
            row[f"score_drop_at_{requested:g}"] = float(score_values[0] - score_values[nearest])
        rows.append(row)
    return rows


def resnet_head_input(
    model: torch.nn.Module, images: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the exact pooled vector consumed by torchvision ResNet's head."""
    x = model.conv1(images)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)
    embeddings = torch.flatten(model.avgpool(x), 1)
    return embeddings, model.fc(embeddings)


def image_hashes(path: Path) -> tuple[str, str]:
    """Return an exact SHA-256 and a compact difference hash."""
    exact = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as image:
        gray = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).ravel()
    value = sum(int(bit) << index for index, bit in enumerate(bits.tolist()))
    return exact, f"{value:016x}"
