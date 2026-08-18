import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models.vision_transformer import VisionTransformer

from cross_model_comparison import (
    center_mass_fraction,
    deletion_benchmark,
    image_hashes,
    merge_checkpoint_predictions,
    reset_module_parameters,
    resnet_gradcam_map,
    select_cross_model_cohort,
    topk_iou,
    vit_rollout_map,
    vit_transformer_attribution_map,
)


def _prediction_frame(predictions):
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    return pd.DataFrame(
        {
            "id": [f"{index:040x}" for index in range(8)],
            "label": labels,
            "probability": [0.8 if value else 0.2 for value in predictions],
            "prediction": predictions,
        }
    )


def test_prediction_matrix_builds_all_eight_strata_and_fixed_controls():
    resnet = _prediction_frame([0, 0, 1, 1, 0, 0, 1, 1])
    vit = _prediction_frame([0, 1, 0, 1, 0, 1, 0, 1])
    merged = merge_checkpoint_predictions(resnet, vit)
    assert merged["stratum"].nunique() == 8
    cohort = select_cross_model_cohort(merged, correct_controls_per_label=1, seed=42)
    assert len(cohort) == 8
    assert cohort["id"].is_unique


class TinyConvModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, 1)

    def forward(self, values):
        features = torch.relu(self.conv(values))
        return self.fc(self.pool(features).flatten(1))


def test_gradcam_returns_common_grid_and_finite_values():
    torch.manual_seed(3)
    model = TinyConvModel()
    image = torch.randn(1, 3, 16, 16)
    explanation, logit = resnet_gradcam_map(
        model, image, target_label=1, target_layer=model.conv, output_grid=4
    )
    assert explanation.shape == (4, 4)
    assert np.isfinite(explanation).all()
    assert np.isfinite(logit)


def _tiny_vit():
    return VisionTransformer(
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


def test_rollout_and_transformer_attribution_use_patch_grid():
    torch.manual_seed(7)
    model = _tiny_vit().eval()
    image = torch.randn(1, 3, 32, 32)
    rollout, rollout_logit = vit_rollout_map(model, image)
    attribution, attribution_logit = vit_transformer_attribution_map(
        model, image, target_label=1
    )
    assert rollout.shape == (2, 2)
    assert attribution.shape == (2, 2)
    assert np.isfinite(rollout).all()
    assert np.isfinite(attribution).all()
    assert np.isclose(rollout_logit, attribution_logit, atol=1e-5)


class PatchScoreModel(nn.Module):
    def forward(self, values):
        top_left = values[:, :, :2, :2].mean(dim=(1, 2, 3))
        return top_left[:, None] * 5.0


def test_common_deletion_benchmark_shares_random_control():
    image = torch.zeros(1, 3, 4, 4)
    image[:, :, :2, :2] = 1.0
    maps = {
        "correct": np.asarray([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        "wrong": np.asarray([[0.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    }
    rows = deletion_benchmark(
        PatchScoreModel(),
        image,
        maps,
        patch_size=2,
        target_label=1,
        fractions=[0.0, 0.25, 0.5, 1.0],
        seed=4,
        blur_kernel=3,
        batch_size=4,
    )
    by_method = {row["method"]: row for row in rows}
    assert {"correct", "wrong", "random", "center_first"}.issubset(by_method)
    assert by_method["correct"]["deletion_auc"] < by_method["wrong"]["deletion_auc"]
    assert all(
        np.isclose(row["random_auc"], by_method["random"]["deletion_auc"])
        for row in rows
    )


def test_center_mass_topk_and_hashes(tmp_path):
    centered = np.zeros((6, 6), dtype=np.float32)
    centered[2:4, 2:4] = 1.0
    corner = np.zeros((6, 6), dtype=np.float32)
    corner[:2, :2] = 1.0
    assert center_mass_fraction(centered) > center_mass_fraction(corner)
    assert topk_iou(centered, centered, fraction=0.2) == 1.0

    path = tmp_path / "sample.png"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(path)
    first = image_hashes(path)
    second = image_hashes(path)
    assert first == second


def test_parameter_reset_changes_multihead_attention_qkv():
    torch.manual_seed(11)
    attention = nn.MultiheadAttention(8, 2, batch_first=True)
    original = attention.in_proj_weight.detach().clone()
    torch.manual_seed(12)
    reset_module_parameters(attention)
    assert not torch.allclose(original, attention.in_proj_weight)
