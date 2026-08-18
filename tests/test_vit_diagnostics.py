import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torchvision.models.vision_transformer import VisionTransformer

from data import make_train_val_frames
from vit_diagnostics import (
    binary_metrics,
    bootstrap_ci,
    build_balanced_concept_bank,
    compute_concept_thresholds,
    concept_band_labels,
    expected_calibration_error,
    fit_independent_concept_models,
    fit_knn_head,
    fit_logistic_head,
    fit_mlp_ensemble,
    make_diagnostic_frames,
    reconstructed_head_logits,
    vit_head_input,
)


def test_diagnostic_split_reproduces_task_split_and_is_disjoint(tmp_path):
    labels = pd.DataFrame(
        {
            "id": [f"sample-{index}" for index in range(200)],
            "label": [index % 2 for index in range(200)],
        }
    )
    labels.to_csv(tmp_path / "train_labels.csv", index=False)
    original_train, original_val = make_train_val_frames(
        str(tmp_path), train_size=80, val_size=40, seed=42
    )
    diagnostic = make_diagnostic_frames(
        tmp_path,
        train_size=80,
        val_size=40,
        holdout_size=40,
        seed=42,
        holdout_seed=1042,
    )
    assert diagnostic.train["id"].tolist() == original_train["id"].tolist()
    assert diagnostic.validation["id"].tolist() == original_val["id"].tolist()
    assert set(diagnostic.train["id"]).isdisjoint(diagnostic.holdout["id"])
    assert set(diagnostic.validation["id"]).isdisjoint(diagnostic.holdout["id"])


def test_train_thresholds_define_extreme_and_moderate_bands():
    frame = pd.DataFrame(
        {
            "id": [f"sample-{index}" for index in range(200)],
            "label": [index % 2 for index in range(200)],
            "proxy": np.linspace(0.0, 1.0, 200),
        }
    )
    threshold = compute_concept_thresholds(frame, ["proxy"]).iloc[0]
    extreme = concept_band_labels(frame["proxy"], threshold, "extreme")
    moderate = concept_band_labels(frame["proxy"], threshold, "moderate")
    assert (extreme == 0).sum() == 40
    assert (extreme == 1).sum() == 40
    assert (moderate == 0).sum() == 40
    assert (moderate == 1).sum() == 40
    assert np.all((extreme < 0) | (moderate < 0))

    bank = build_balanced_concept_bank(
        frame,
        concept="proxy",
        thresholds=threshold,
        max_per_cell=10,
        seed=42,
    )
    counts = bank.groupby(["concept_label", "label"]).size()
    assert counts.tolist() == [10, 10, 10, 10]


def test_exact_cls_embedding_reconstructs_torchvision_vit_forward():
    model = VisionTransformer(
        image_size=32,
        patch_size=16,
        num_layers=1,
        num_heads=2,
        hidden_dim=16,
        mlp_dim=32,
        num_classes=1,
        dropout=0.0,
        attention_dropout=0.0,
    ).eval()
    images = torch.randn(3, 3, 32, 32)
    embeddings, logits = vit_head_input(model, images)
    assert embeddings.shape == (3, 16)
    assert torch.allclose(logits, model(images), atol=1e-7)
    assert torch.allclose(logits, reconstructed_head_logits(model, embeddings), atol=1e-7)


def test_independent_concept_models_generalize_on_synthetic_holdout():
    rng = np.random.default_rng(42)
    train_labels = np.repeat([0, 1], 100)
    train = rng.normal(size=(200, 8)).astype(np.float32)
    train[:, 0] += train_labels * 4.0 - 2.0
    test_labels = np.repeat([0, 1], 60)
    test = rng.normal(size=(120, 8)).astype(np.float32)
    test[:, 0] += test_labels * 4.0 - 2.0
    models = fit_independent_concept_models(
        train, train_labels, seed=42, cv_folds=3, n_jobs=1
    )
    assert roc_auc_score(test_labels, models.linear.decision_function(test)) > 0.95
    assert roc_auc_score(test_labels, models.car.decision_function(test)) > 0.95
    assert np.isclose(np.linalg.norm(models.cav), 1.0)


def test_metrics_and_bootstrap_are_deterministic():
    labels = np.repeat([0, 1], 20)
    probabilities = np.concatenate([np.linspace(0.05, 0.4, 20), np.linspace(0.6, 0.95, 20)])
    assert expected_calibration_error(labels, probabilities) < 0.25
    metrics = binary_metrics(labels, probabilities, threshold=0.5)
    assert metrics["auc"] == 1.0
    assert metrics["sensitivity"] == 1.0
    first = bootstrap_ci(
        labels,
        probabilities,
        metric=lambda y, p: float(roc_auc_score(y, p)),
        repetitions=50,
        seed=42,
        strata=labels,
    )
    second = bootstrap_ci(
        labels,
        probabilities,
        metric=lambda y, p: float(roc_auc_score(y, p)),
        repetitions=50,
        seed=42,
        strata=labels,
    )
    assert first == second == (1.0, 1.0)


def test_frozen_head_estimators_and_small_mlp_smoke():
    rng = np.random.default_rng(7)
    labels = np.repeat([0, 1], 60)
    activations = rng.normal(size=(120, 8)).astype(np.float32)
    activations[:, :2] += labels[:, None] * 2.0 - 1.0
    logistic = fit_logistic_head(activations, labels, seed=7, cv_folds=2, n_jobs=1)
    knn = fit_knn_head(
        activations, labels, seed=7, tuning_size=100, cv_folds=2, n_jobs=1
    )
    assert roc_auc_score(labels, logistic.train_probabilities) > 0.9
    assert roc_auc_score(labels, knn.train_probabilities) > 0.9
    assert np.unique(knn.train_probabilities).size > 2

    train_probabilities, outputs, metadata = fit_mlp_ensemble(
        activations,
        labels,
        prediction_sets={"test": activations[:20]},
        seeds=[7],
        device=torch.device("cpu"),
        hidden_dim=8,
        batch_size=32,
        max_epochs=2,
        patience=1,
    )
    assert train_probabilities.shape == (120,)
    assert outputs["test"].shape == (20,)
    assert len(metadata["selected_epochs"]) == 1
    assert 0.0 < metadata["operating_threshold"] < 1.0
