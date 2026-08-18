"""Reusable ViT interpretability primitives.

The functions in this module are intentionally independent from experiment paths.
They support class-specific LeGrad maps, patch occlusion faithfulness checks, and
linear/nonlinear concept probes for TCAV and CAR analyses.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from torchcam.methods import GradCAM
from torchvision.transforms.functional import gaussian_blur

from metrics import trapezoid_integral


PROXY_CONCEPTS = (
    "nuclear_density_proxy",
    "tissue_fraction",
    "hematoxylin_dominance",
    "eosin_dominance",
    "focus_score",
)


def normalize_map(values: np.ndarray, positive_only: bool = True) -> np.ndarray:
    """Return a finite min-max normalized map without changing its shape."""
    result = np.asarray(values, dtype=np.float32).copy()
    result[~np.isfinite(result)] = 0.0
    if positive_only:
        result = np.maximum(result, 0.0)
    minimum = float(result.min())
    maximum = float(result.max())
    if maximum - minimum <= 1e-12:
        return np.zeros_like(result)
    return (result - minimum) / (maximum - minimum)


def spatial_metrics(values: np.ndarray) -> dict[str, float]:
    """Compute scale-independent spatial metrics on a 2-D explanation map."""
    explanation = normalize_map(values)
    height, width = explanation.shape
    total = float(explanation.sum())
    if total <= 1e-12:
        return {
            "entropy_normalized": 0.0,
            "area_above_half": 0.0,
            "centroid_x": 0.5,
            "centroid_y": 0.5,
            "mean_activation": 0.0,
            "max_activation": 0.0,
        }

    probabilities = explanation.ravel() / total
    positive = probabilities > 0
    entropy = -float(np.sum(probabilities[positive] * np.log(probabilities[positive])))
    entropy /= float(np.log(probabilities.size))

    y_coords = np.linspace(0.0, 1.0, height, dtype=np.float32)
    x_coords = np.linspace(0.0, 1.0, width, dtype=np.float32)
    centroid_y = float((explanation * y_coords[:, None]).sum() / total)
    centroid_x = float((explanation * x_coords[None, :]).sum() / total)

    return {
        "entropy_normalized": entropy,
        "area_above_half": float(np.mean(explanation > 0.5)),
        "centroid_x": centroid_x,
        "centroid_y": centroid_y,
        "mean_activation": float(explanation.mean()),
        "max_activation": float(explanation.max()),
    }


def visual_proxy_scores(image: Image.Image | np.ndarray) -> dict[str, float]:
    """Measure reproducible visual proxies, not pathology-validated concepts."""
    array = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image)
    array = array.astype(np.float32) / 255.0
    red, green, blue = array[..., 0], array[..., 1], array[..., 2]
    gray = 0.299 * red + 0.587 * green + 0.114 * blue
    saturation = array.max(axis=-1) - array.min(axis=-1)
    tissue = (gray < 0.92) & (saturation > 0.04)
    tissue_count = max(int(tissue.sum()), 1)

    purple_strength = np.maximum((red + blue) * 0.5 - green, 0.0)
    eosin_strength = np.maximum(red - (green + blue) * 0.5, 0.0)
    nuclear = tissue & (gray < 0.65) & (purple_strength > 0.025)

    padded = np.pad(gray, 1, mode="reflect")
    laplacian = (
        -4.0 * padded[1:-1, 1:-1]
        + padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
    )

    return {
        "nuclear_density_proxy": float(nuclear.sum() / tissue_count),
        "tissue_fraction": float(tissue.mean()),
        "hematoxylin_dominance": float(purple_strength[tissue].mean()) if tissue.any() else 0.0,
        "eosin_dominance": float(eosin_strength[tissue].mean()) if tissue.any() else 0.0,
        "focus_score": float(np.var(laplacian)),
    }


def select_balanced_extremes(
    scored_frame: pd.DataFrame,
    concepts: Sequence[str],
    examples_per_side: int,
    label_column: str = "label",
) -> pd.DataFrame:
    """Build concept-positive/negative sets balanced across task labels."""
    labels = sorted(scored_frame[label_column].unique().tolist())
    if examples_per_side < len(labels) or examples_per_side % len(labels) != 0:
        raise ValueError("examples_per_side must be divisible by the number of task labels")
    per_label = examples_per_side // len(labels)
    records: list[pd.DataFrame] = []

    for concept in concepts:
        if concept not in scored_frame.columns:
            raise KeyError(f"Missing proxy score column: {concept}")
        for label in labels:
            group = scored_frame[scored_frame[label_column] == label].sort_values(
                concept, kind="mergesort"
            )
            if len(group) < 2 * per_label:
                raise ValueError(f"Not enough label={label} candidates for {concept}")
            negative = group.head(per_label).copy()
            positive = group.tail(per_label).copy()
            negative["concept_present"] = 0
            positive["concept_present"] = 1
            for selected in (negative, positive):
                selected["concept"] = concept
                selected["proxy_score"] = selected[concept]
                records.append(selected)

    columns = ["id", label_column, "concept", "concept_present", "proxy_score"]
    return pd.concat(records, ignore_index=True)[columns]


class AttentionCapture(AbstractContextManager):
    """Patch torchvision MultiheadAttention to expose graph-connected weights."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.attentions: list[list[torch.Tensor]] = []
        self.layer_outputs: list[list[torch.Tensor]] = []
        self._original_forwards: list = []
        self._hooks: list = []

    @staticmethod
    def _patched_forward(module, bucket):
        def forward(
            query,
            key=None,
            value=None,
            key_padding_mask=None,
            need_weights=False,
            attn_mask=None,
            average_attn_weights=True,
            is_causal=False,
            **_kwargs,
        ):
            if key_padding_mask is not None or attn_mask is not None or is_causal:
                raise NotImplementedError("AttentionCapture supports unmasked ViT self-attention only")
            key = query if key is None else key
            value = query if value is None else value
            batch, tokens, embedding = query.shape
            heads = module.num_heads
            head_dim = embedding // heads

            qkv = F.linear(query, module.in_proj_weight, module.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.reshape(batch, tokens, heads, head_dim).transpose(1, 2)
            k = k.reshape(batch, tokens, heads, head_dim).transpose(1, 2)
            v = v.reshape(batch, tokens, heads, head_dim).transpose(1, 2)

            attention = F.softmax((q @ k.transpose(-2, -1)) * (head_dim**-0.5), dim=-1)
            if module.training and float(module.dropout) > 0:
                attention = F.dropout(attention, p=float(module.dropout))
            bucket.append(attention)

            output = attention @ v
            output = output.transpose(1, 2).reshape(batch, tokens, embedding)
            output = module.out_proj(output)
            weights = None
            if need_weights:
                weights = attention.mean(dim=1) if average_attn_weights else attention
            return output, weights

        return forward

    def clear(self):
        for bucket in self.attentions + self.layer_outputs:
            bucket.clear()

    def __enter__(self):
        for layer in self.model.encoder.layers:
            attention_bucket: list[torch.Tensor] = []
            output_bucket: list[torch.Tensor] = []
            module = layer.self_attention
            self.attentions.append(attention_bucket)
            self.layer_outputs.append(output_bucket)
            self._original_forwards.append(module.forward)
            module.forward = self._patched_forward(module, attention_bucket)
            self._hooks.append(
                layer.register_forward_hook(
                    lambda _module, _inputs, output, bucket=output_bucket: bucket.append(output)
                )
            )
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for layer, original in zip(self.model.encoder.layers, self._original_forwards):
            layer.self_attention.forward = original
        for hook in self._hooks:
            hook.remove()
        return False


def _binary_target(logits: torch.Tensor, target_label: int) -> torch.Tensor:
    sign = 1.0 if int(target_label) == 1 else -1.0
    return sign * logits.reshape(-1)


def legrad_map(
    model: torch.nn.Module,
    image: torch.Tensor,
    target_label: int | None = None,
) -> tuple[np.ndarray, float, int]:
    """Compute a class-specific LeGrad map for a single image."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.shape[0] != 1:
        raise ValueError("legrad_map currently expects exactly one image")

    model.eval()
    model.zero_grad(set_to_none=True)
    with AttentionCapture(model) as capture:
        logits = model(image)
        predicted = int(logits[0, 0].detach() >= 0)
        target_label = predicted if target_label is None else int(target_label)

        layer_maps = []
        for attention_bucket, output_bucket in zip(capture.attentions, capture.layer_outputs):
            if len(attention_bucket) != 1 or len(output_bucket) != 1:
                raise RuntimeError("Expected exactly one attention and token tensor per layer")
            attention = attention_bucket[0]
            tokens = output_bucket[0]
            normalized_tokens = model.encoder.ln(tokens)
            proto_logits = model.heads(normalized_tokens.mean(dim=1))
            proto_score = _binary_target(proto_logits, target_label).sum()
            gradient = torch.autograd.grad(
                proto_score, attention, retain_graph=True, create_graph=False
            )[0]
            # Average positive sensitivity over attention heads and query rows.
            layer_maps.append(gradient.clamp(min=0).mean(dim=(1, 2))[:, 1:])

        relevance = torch.stack(layer_maps, dim=0).mean(dim=0)[0]
        patch_count = int(relevance.numel())
        grid_size = int(round(patch_count**0.5))
        if grid_size * grid_size != patch_count:
            raise ValueError(f"Patch token count {patch_count} is not a square grid")
        result = relevance.detach().cpu().numpy().reshape(grid_size, grid_size)
    return normalize_map(result), float(logits[0, 0].detach().cpu()), target_label


def reshape_vit_patch_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """Expose ViT patch tokens as a square channel-first feature map."""
    if tokens.ndim != 3:
        raise ValueError("Expected ViT tokens with shape [batch, tokens, channels]")
    patches = tokens[:, 1:, :]
    patch_count = int(patches.shape[1])
    grid_size = int(round(patch_count**0.5))
    if grid_size * grid_size != patch_count:
        raise ValueError(f"Patch token count {patch_count} is not a square grid")
    return patches.reshape(
        patches.shape[0], grid_size, grid_size, patches.shape[2]
    ).permute(0, 3, 1, 2)


def vit_gradcam_map(
    model: torch.nn.Module,
    image: torch.Tensor,
    target_label: int | None = None,
    target_layer: torch.nn.Module | None = None,
) -> tuple[np.ndarray, float, int]:
    """Compute TorchCAM Grad-CAM from pre-attention ViT patch-token activations."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.shape[0] != 1:
        raise ValueError("vit_gradcam_map currently expects exactly one image")

    model.eval()
    model.zero_grad(set_to_none=True)
    layer = model.encoder.layers[-1].ln_1 if target_layer is None else target_layer
    try:
        with GradCAM(
            model,
            target_layer=layer,
            reshape_transform=reshape_vit_patch_tokens,
        ) as extractor:
            logits = model(image)
            if logits.numel() != 1:
                raise ValueError("vit_gradcam_map expects a binary model with one logit")
            predicted = int(logits.reshape(-1)[0].detach() >= 0)
            target_label = predicted if target_label is None else int(target_label)
            if target_label not in (0, 1):
                raise ValueError("target_label must be 0 or 1")
            binary_scores = torch.cat((-logits.reshape(-1, 1), logits.reshape(-1, 1)), dim=1)
            cams = extractor(class_idx=target_label, scores=binary_scores)
            if len(cams) != 1:
                raise RuntimeError(f"Expected one Grad-CAM map, received {len(cams)}")
            cam = cams[0][0]
            if not torch.isfinite(cam).all():
                raise RuntimeError("ViT Grad-CAM produced non-finite values")
            result = cam.detach().cpu().numpy()
            logit = float(logits.reshape(-1)[0].detach().cpu())
    finally:
        model.zero_grad(set_to_none=True)

    return normalize_map(result), logit, target_label


def _target_probability(logits: torch.Tensor, target_label: int) -> torch.Tensor:
    probability = torch.sigmoid(logits.reshape(-1))
    return probability if int(target_label) == 1 else 1.0 - probability


def _blurred_baseline(image: torch.Tensor, kernel_size: int) -> torch.Tensor:
    if kernel_size % 2 == 0:
        kernel_size += 1
    sigma = max(float(kernel_size) / 6.0, 1.0)
    return gaussian_blur(image, [kernel_size, kernel_size], [sigma, sigma])


def patch_occlusion_map(
    model: torch.nn.Module,
    image: torch.Tensor,
    patch_size: int,
    batch_size: int = 32,
    target_label: int | None = None,
    blur_kernel: int = 31,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Measure predicted-class score drops after blur-replacing each image patch."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.shape[0] != 1:
        raise ValueError("patch_occlusion_map currently expects exactly one image")
    _, _, height, width = image.shape
    if height % patch_size or width % patch_size:
        raise ValueError("Image dimensions must be divisible by patch_size")

    model.eval()
    baseline = _blurred_baseline(image, blur_kernel)
    coordinates = [
        (y, x)
        for y in range(0, height, patch_size)
        for x in range(0, width, patch_size)
    ]
    with torch.no_grad():
        base_logits = model(image)
        predicted = int(base_logits[0, 0] >= 0)
        target_label = predicted if target_label is None else int(target_label)
        base_score = float(_target_probability(base_logits, target_label)[0].cpu())
        scores = []
        for start in range(0, len(coordinates), batch_size):
            chunk = coordinates[start : start + batch_size]
            occluded = image.repeat(len(chunk), 1, 1, 1)
            for index, (y, x) in enumerate(chunk):
                occluded[index, :, y : y + patch_size, x : x + patch_size] = baseline[
                    0, :, y : y + patch_size, x : x + patch_size
                ]
            scores.extend(_target_probability(model(occluded), target_label).cpu().tolist())

    raw = base_score - np.asarray(scores, dtype=np.float32)
    raw = raw.reshape(height // patch_size, width // patch_size)
    return normalize_map(raw), raw, base_score, target_label


def deletion_curve(
    model: torch.nn.Module,
    image: torch.Tensor,
    relevance: np.ndarray,
    patch_size: int,
    target_label: int,
    fractions: Sequence[float],
    seed: int,
    blur_kernel: int = 31,
) -> dict[str, object]:
    """Compare relevance-ranked deletion against a deterministic random order."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    _, _, height, width = image.shape
    coordinates = [
        (y, x)
        for y in range(0, height, patch_size)
        for x in range(0, width, patch_size)
    ]
    if relevance.size != len(coordinates):
        raise ValueError("Relevance map does not match the requested patch grid")

    ranked = np.argsort(-np.asarray(relevance).ravel())
    random_ranked = np.random.default_rng(seed).permutation(len(coordinates))
    baseline = _blurred_baseline(image, blur_kernel)

    variants = []
    for order in (ranked, random_ranked):
        for fraction in fractions:
            changed = image.clone()
            count = int(round(float(fraction) * len(coordinates)))
            for coordinate_index in order[:count]:
                y, x = coordinates[int(coordinate_index)]
                changed[0, :, y : y + patch_size, x : x + patch_size] = baseline[
                    0, :, y : y + patch_size, x : x + patch_size
                ]
            variants.append(changed)

    with torch.no_grad():
        logits = model(torch.cat(variants, dim=0))
        scores = _target_probability(logits, target_label).detach().cpu().numpy()
    split = len(fractions)
    ranked_scores = scores[:split]
    random_scores = scores[split:]
    fraction_array = np.asarray(fractions, dtype=np.float32)
    return {
        "fractions": fraction_array.tolist(),
        "ranked_scores": ranked_scores.tolist(),
        "random_scores": random_scores.tolist(),
        "deletion_auc": trapezoid_integral(ranked_scores, fraction_array),
        "random_auc": trapezoid_integral(random_scores, fraction_array),
        "faithfulness_gain": trapezoid_integral(random_scores, fraction_array)
        - trapezoid_integral(ranked_scores, fraction_array),
    }


def forward_tokens(
    model: torch.nn.Module, images: torch.Tensor, layer_index: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run torchvision ViT and expose the tokens after one encoder layer."""
    layers = list(model.encoder.layers)
    if layer_index < 0:
        layer_index += len(layers)
    if not 0 <= layer_index < len(layers):
        raise IndexError(f"layer_index {layer_index} is outside 0..{len(layers) - 1}")

    tokens = model._process_input(images)
    class_token = model.class_token.expand(images.shape[0], -1, -1)
    tokens = torch.cat([class_token, tokens], dim=1)
    tokens = tokens + model.encoder.pos_embedding
    tokens = model.encoder.dropout(tokens)
    selected = None
    for index, layer in enumerate(layers):
        tokens = layer(tokens)
        if index == layer_index:
            selected = tokens
    logits = model.heads(model.encoder.ln(tokens)[:, 0])
    if selected is None:
        raise RuntimeError("Failed to capture the requested ViT layer")
    return logits, selected


@dataclass
class ConceptProbeResult:
    linear_auc: float
    linear_accuracy: float
    car_auc: float
    car_accuracy: float
    cav: np.ndarray
    linear_model: Pipeline
    car_model: Pipeline


def fit_concept_probes(
    activations: np.ndarray,
    concept_labels: np.ndarray,
    seed: int,
    test_size: float = 0.25,
) -> ConceptProbeResult:
    """Fit a linear CAV probe and an RBF-SVC CAR probe on one split."""
    x_train, x_test, y_train, y_test = train_test_split(
        np.asarray(activations),
        np.asarray(concept_labels),
        test_size=test_size,
        stratify=concept_labels,
        random_state=seed,
    )
    linear_model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "probe",
                LinearSVC(class_weight="balanced", random_state=seed, max_iter=10000),
            ),
        ]
    )
    car_model = Pipeline(
        [
            ("scale", StandardScaler()),
            ("probe", SVC(kernel="rbf", class_weight="balanced", gamma="scale")),
        ]
    )
    linear_model.fit(x_train, y_train)
    car_model.fit(x_train, y_train)
    linear_scores = linear_model.decision_function(x_test)
    car_scores = car_model.decision_function(x_test)

    scaler: StandardScaler = linear_model.named_steps["scale"]
    classifier: LinearSVC = linear_model.named_steps["probe"]
    cav = classifier.coef_[0] / np.maximum(scaler.scale_, 1e-12)
    cav /= max(float(np.linalg.norm(cav)), 1e-12)

    return ConceptProbeResult(
        linear_auc=float(roc_auc_score(y_test, linear_scores)),
        linear_accuracy=float(accuracy_score(y_test, linear_scores >= 0)),
        car_auc=float(roc_auc_score(y_test, car_scores)),
        car_accuracy=float(accuracy_score(y_test, car_scores >= 0)),
        cav=cav.astype(np.float32),
        linear_model=linear_model,
        car_model=car_model,
    )


def permutation_pvalue(
    first: Iterable[float],
    second: Iterable[float],
    permutations: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Return a two-sided permutation p-value and observed mean difference."""
    first_array = np.asarray(list(first), dtype=np.float64)
    second_array = np.asarray(list(second), dtype=np.float64)
    observed = float(first_array.mean() - second_array.mean())
    combined = np.concatenate([first_array, second_array])
    rng = np.random.default_rng(seed)
    exceedances = 0
    for _ in range(permutations):
        shuffled = rng.permutation(combined)
        difference = shuffled[: len(first_array)].mean() - shuffled[len(first_array) :].mean()
        exceedances += abs(difference) >= abs(observed)
    return float((exceedances + 1) / (permutations + 1)), observed


def standardized_mean_difference(
    first: Iterable[float], second: Iterable[float]
) -> float:
    """Return Cohen's d using the pooled sample standard deviation."""
    first_array = np.asarray(list(first), dtype=np.float64)
    second_array = np.asarray(list(second), dtype=np.float64)
    numerator = (len(first_array) - 1) * first_array.var(ddof=1)
    numerator += (len(second_array) - 1) * second_array.var(ddof=1)
    denominator = len(first_array) + len(second_array) - 2
    pooled = float(np.sqrt(numerator / denominator)) if denominator > 0 else 0.0
    difference = float(first_array.mean() - second_array.mean())
    return difference / pooled if pooled > 1e-12 else 0.0


def holm_adjusted_pvalues(p_values: Sequence[float]) -> np.ndarray:
    """Adjust a family of p-values with Holm's step-down procedure."""
    values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running_max = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        candidate = min((count - rank) * values[index], 1.0)
        running_max = max(running_max, candidate)
        adjusted[index] = running_max
    return adjusted
