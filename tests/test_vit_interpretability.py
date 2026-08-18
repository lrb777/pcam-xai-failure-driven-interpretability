import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torchvision.models.vision_transformer import VisionTransformer

from vit_interpretability import (
    deletion_curve,
    fit_concept_probes,
    forward_tokens,
    holm_adjusted_pvalues,
    legrad_map,
    normalize_map,
    patch_occlusion_map,
    reshape_vit_patch_tokens,
    select_balanced_extremes,
    spatial_metrics,
    standardized_mean_difference,
    vit_gradcam_map,
    visual_proxy_scores,
)


def test_normalize_map_and_spatial_metrics_are_stable():
    assert np.array_equal(normalize_map(np.ones((2, 2))), np.zeros((2, 2)))
    explanation = np.zeros((3, 3), dtype=np.float32)
    explanation[0, 0] = 1.0
    metrics = spatial_metrics(explanation)
    assert metrics["centroid_x"] == 0.0
    assert metrics["centroid_y"] == 0.0
    assert metrics["entropy_normalized"] == 0.0


def test_visual_proxy_scores_distinguish_tissue_like_color_from_white():
    white = Image.fromarray(np.full((32, 32, 3), 255, dtype=np.uint8))
    purple = Image.fromarray(
        np.tile(np.array([[[100, 45, 135]]], dtype=np.uint8), (32, 32, 1))
    )
    white_scores = visual_proxy_scores(white)
    purple_scores = visual_proxy_scores(purple)
    assert purple_scores["tissue_fraction"] > white_scores["tissue_fraction"]
    assert purple_scores["hematoxylin_dominance"] > white_scores["hematoxylin_dominance"]
    assert purple_scores["nuclear_density_proxy"] > white_scores["nuclear_density_proxy"]


def test_select_balanced_extremes_avoids_task_label_confounding():
    frame = pd.DataFrame(
        {
            "id": [f"sample-{index}" for index in range(20)],
            "label": [0] * 10 + [1] * 10,
            "proxy": list(range(10)) + list(range(10)),
        }
    )
    bank = select_balanced_extremes(frame, ["proxy"], examples_per_side=4)
    counts = bank.groupby(["concept_present", "label"]).size()
    assert set(counts.tolist()) == {2}
    positives = bank[bank["concept_present"] == 1]["proxy_score"]
    negatives = bank[bank["concept_present"] == 0]["proxy_score"]
    assert positives.min() > negatives.max()


def test_linear_and_car_concept_probes_recover_separable_concept():
    rng = np.random.default_rng(42)
    labels = np.repeat([0, 1], 80)
    activations = rng.normal(size=(160, 8)).astype(np.float32)
    activations[:, 0] += labels * 4.0 - 2.0
    result = fit_concept_probes(activations, labels, seed=42)
    assert result.linear_auc > 0.95
    assert result.car_auc > 0.95
    assert result.cav.shape == (8,)
    assert np.isclose(np.linalg.norm(result.cav), 1.0)


def test_effect_size_and_holm_adjustment_are_well_formed():
    effect = standardized_mean_difference([2.0, 3.0, 4.0], [0.0, 1.0, 2.0])
    assert effect > 0
    adjusted = holm_adjusted_pvalues([0.01, 0.04, 0.20])
    assert np.all(adjusted >= np.array([0.01, 0.04, 0.20]))
    assert np.all(adjusted <= 1.0)


def tiny_vit():
    model = VisionTransformer(
        image_size=32,
        patch_size=16,
        num_layers=2,
        num_heads=2,
        hidden_dim=16,
        mlp_dim=32,
        num_classes=1,
        dropout=0.0,
        attention_dropout=0.0,
    )
    with torch.no_grad():
        model.heads.head.weight.fill_(0.1)
        model.heads.head.bias.zero_()
    return model.eval()


def test_forward_tokens_and_legrad_return_finite_patch_map():
    torch.manual_seed(42)
    model = tiny_vit()
    image = torch.randn(1, 3, 32, 32)
    logits, tokens = forward_tokens(model, image, layer_index=1)
    assert logits.shape == (1, 1)
    assert tokens.shape == (1, 5, 16)

    explanation, _logit, target = legrad_map(model, image, target_label=1)
    assert explanation.shape == (2, 2)
    assert np.isfinite(explanation).all()
    assert target == 1
    assert explanation.max() > 0


def test_vit_token_reshape_preserves_patch_values_and_gradients():
    tokens = torch.arange(1 * 5 * 3, dtype=torch.float32).reshape(1, 5, 3)
    tokens.requires_grad_()
    grid = reshape_vit_patch_tokens(tokens)

    assert grid.shape == (1, 3, 2, 2)
    assert torch.equal(grid[:, :, 0, 0], tokens[:, 1, :])
    grid.sum().backward()
    assert torch.equal(tokens.grad[:, 0, :], torch.zeros(1, 3))
    assert torch.equal(tokens.grad[:, 1:, :], torch.ones(1, 4, 3))


def test_vit_gradcam_returns_finite_map_without_changing_logits_or_hooks():
    torch.manual_seed(43)
    model = tiny_vit()
    with torch.no_grad():
        model.heads.head.weight.copy_(torch.linspace(-0.2, 0.2, 16).reshape(1, -1))
    image = torch.randn(1, 3, 32, 32)
    target_layer = model.encoder.layers[-1].ln_1
    hook_count = len(target_layer._forward_hooks)
    with torch.no_grad():
        before = float(model(image)[0, 0])

    explanation, captured, target = vit_gradcam_map(model, image, target_label=1)

    with torch.no_grad():
        after = float(model(image)[0, 0])
    assert explanation.shape == (2, 2)
    assert np.isfinite(explanation).all()
    assert explanation.max() > explanation.min()
    assert target == 1
    assert np.isclose(captured, before, atol=1e-7)
    assert np.isclose(after, before, atol=1e-7)
    assert len(target_layer._forward_hooks) == hook_count


class TopLeftModel(nn.Module):
    def forward(self, images):
        return images[:, :, :16, :16].mean(dim=(1, 2, 3), keepdim=False).unsqueeze(1) * 5


def test_patch_occlusion_and_deletion_curve_use_model_score_changes():
    model = TopLeftModel().eval()
    image = torch.zeros(1, 1, 32, 32)
    image[:, :, :16, :16] = 1.0
    explanation, raw, base_score, target = patch_occlusion_map(
        model,
        image,
        patch_size=16,
        batch_size=2,
        target_label=1,
        blur_kernel=7,
    )
    assert explanation.shape == (2, 2)
    assert raw[0, 0] == raw.max()
    assert base_score > 0.5
    assert target == 1

    curve = deletion_curve(
        model,
        image,
        explanation,
        patch_size=16,
        target_label=1,
        fractions=[0.0, 0.5, 1.0],
        seed=42,
        blur_kernel=7,
    )
    assert len(curve["ranked_scores"]) == 3
    assert np.isfinite(curve["deletion_auc"])
