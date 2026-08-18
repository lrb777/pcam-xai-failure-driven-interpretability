"""Unit tests for the counterfactual intervention experiment.

Covers cohort selection, fixed target definition, intervention ordering,
constant-map handling, and paired bootstrap statistics. No model or GPU is
required; all tests use synthetic tensors and frames.
"""

import json
import math

import numpy as np
import pandas as pd
import torch

from counterfactual_intervention import (
    binary_target_score,
    build_intervention_variants,
    corrected_after,
    curve_auc,
    effective_random_seeds,
    holm_adjust,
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
from run_counterfactual_intervention import is_valid_cache, outcome_sample_counts


def make_cohort():
    rows = []
    for index in range(10):
        rows.append(
            {
                "id": f"fp-{index:04d}",
                "label": 0,
                "resnet_prediction": 0,
                "vit_prediction": 1,
                "stratum": "resnet_tn_vit_fp",
                "comparison_group": "resnet_correct_vit_wrong",
            }
        )
    for index in range(10):
        rows.append(
            {
                "id": f"fn-{index:04d}",
                "label": 1,
                "resnet_prediction": 1,
                "vit_prediction": 0,
                "stratum": "resnet_tp_vit_fn",
                "comparison_group": "resnet_correct_vit_wrong",
            }
        )
    for index in range(4):
        rows.append(
            {
                "id": f"other-{index:04d}",
                "label": 0,
                "resnet_prediction": 0,
                "vit_prediction": 0,
                "stratum": "both_tn",
                "comparison_group": "both_correct",
            }
        )
    return pd.DataFrame(rows)


def test_cohort_selection_keeps_exact_fixed_group():
    cohort = make_cohort()
    selected = select_resnet_correct_vit_wrong(cohort)
    assert len(selected) == 20
    assert set(selected["stratum"]) == {"resnet_tn_vit_fp", "resnet_tp_vit_fn"}
    assert int((selected["stratum"] == "resnet_tn_vit_fp").sum()) == 10
    assert int((selected["stratum"] == "resnet_tp_vit_fn").sum()) == 10
    # Invariants: ResNet correct, ViT wrong on every selected image.
    assert bool((selected["resnet_prediction"] == selected["label"]).all())
    assert bool((selected["vit_prediction"] != selected["label"]).all())


def test_cohort_selection_rejects_unexpected_strata():
    cohort = make_cohort()
    cohort.loc[0, "stratum"] = "both_tp"
    try:
        select_resnet_correct_vit_wrong(cohort)
        raise AssertionError("Expected a RuntimeError for an unexpected stratum")
    except RuntimeError:
        pass


def test_intervention_outcome_maps_strata_to_fp_fn():
    assert intervention_outcome(0, 1) == "FP"
    assert intervention_outcome(1, 0) == "FN"
    for label, prediction in ((0, 0), (1, 1)):
        try:
            intervention_outcome(label, prediction)
            raise AssertionError("Expected ValueError for a ViT-correct sample")
        except ValueError:
            pass


def test_binary_target_score_sign_policy():
    logits = torch.tensor([1.5, -2.0])
    # FP: target class 1 -> +logit
    assert float(binary_target_score(logits, 1)[0]) == 1.5
    assert float(binary_target_score(logits, 1)[1]) == -2.0
    # FN: target class 0 -> -logit
    assert float(binary_target_score(logits, 0)[0]) == -1.5
    assert float(binary_target_score(logits, 0)[1]) == 2.0


def test_pilot_selection_is_fixed_and_balanced():
    cohort = select_resnet_correct_vit_wrong(make_cohort())
    first = select_balanced_pilot(cohort, samples_per_outcome=3, seed=42)
    second = select_balanced_pilot(cohort, samples_per_outcome=3, seed=42)
    assert first["id"].tolist() == second["id"].tolist()
    assert first["intervention_outcome"].value_counts().to_dict() == {
        "FP": 3,
        "FN": 3,
    }


def test_patch_coordinates_are_row_major():
    coordinates = patch_coordinates(4, 4, 2)
    assert len(coordinates) == 4
    assert coordinates[0] == (0, 0)
    assert coordinates[1] == (0, 2)
    assert coordinates[2] == (2, 0)
    assert coordinates[3] == (2, 2)


def test_random_orders_are_fixed_and_shared():
    seeds = effective_random_seeds(42, "00112233abcdef", [100, 101, 102])
    orders = sample_random_orders(4, seeds)
    assert len(orders) == 3
    for order in orders:
        assert sorted(order.tolist()) == [0, 1, 2, 3]
    again = sample_random_orders(4, seeds)
    assert all(np.array_equal(a, b) for a, b in zip(orders, again, strict=True))


def test_every_declared_random_seed_changes_the_effective_order():
    first_seeds = effective_random_seeds(42, "00112233abcdef", [100, 101, 102])
    second_seeds = effective_random_seeds(42, "00112233abcdef", [100, 999, 102])
    assert first_seeds[0] == second_seeds[0]
    assert first_seeds[1] != second_seeds[1]
    first = sample_random_orders(196, first_seeds)
    second = sample_random_orders(196, second_seeds)
    assert np.array_equal(first[0], second[0])
    assert not np.array_equal(first[1], second[1])


def test_effective_random_seeds_reject_duplicates():
    try:
        effective_random_seeds(42, "00112233abcdef", [100, 100])
        raise AssertionError("Expected duplicate control seeds to be rejected")
    except ValueError:
        pass


def test_method_orders_hotspot_descending_bottom_ascending():
    values = np.array([[4.0, 3.0], [2.0, 1.0]])
    random_orders = [np.array([3, 2, 1, 0]), np.array([0, 1, 2, 3])]
    orders = make_method_orders(values, random_orders)
    assert orders["hotspot"].tolist() == [0, 1, 2, 3]
    assert orders["bottom"].tolist() == [3, 2, 1, 0]
    assert np.array_equal(orders["random_0"], random_orders[0])
    assert np.array_equal(orders["random_1"], random_orders[1])


def test_intervention_variants_use_same_patch_counts_and_baseline():
    image = torch.arange(4 * 4 * 3, dtype=torch.float32).reshape(1, 3, 4, 4)
    baseline = image_channel_mean_baseline(image)
    coordinates = patch_coordinates(4, 4, 2)
    orders = {
        "hotspot": np.array([0, 1, 2, 3]),
        "bottom": np.array([3, 2, 1, 0]),
    }
    variants = build_intervention_variants(
        image, baseline, orders, coordinates, [0.0, 0.25, 0.5], 2
    )
    assert len(variants) == 2 * 3
    for name, fraction, tensor in variants:
        count = int(round(fraction * 4))
        changed_pixels = int((tensor != image).sum())
        assert changed_pixels == count * 2 * 2 * 3


def test_margin_drop_and_retention():
    assert margin_drop(3.0, 1.0) == 2.0
    assert retention(4.0, 2.0) == 0.5
    assert retention(4.0, 5.0) == 1.25  # no upper clip; score can increase
    assert retention(0.0, 1.0) == 0.0


def test_prediction_and_correction_use_logit_sign():
    assert prediction_after(0.3) == 1
    assert prediction_after(-0.3) == 0
    assert corrected_after(0.3, 1) is True
    assert corrected_after(0.3, 0) is False
    assert corrected_after(-1.0, 0) is True


def test_curve_auc_matches_trapezoid():
    assert curve_auc([1.0, 0.5, 0.0], [0.0, 0.5, 1.0]) == 0.5


def test_paired_bootstrap_is_deterministic_and_ci_contains_mean():
    differences = [1.0, 2.0, 3.0, 2.5, 1.5]
    first = summarize_paired(differences, repetitions=500, seed=42)
    second = summarize_paired(differences, repetitions=500, seed=42)
    assert first["mean"] == second["mean"]
    assert first["ci_low"] == second["ci_low"]
    assert first["ci_high"] == second["ci_high"]
    assert first["mean"] == 2.0
    assert first["ci_low"] <= first["mean"] <= first["ci_high"]
    assert 0.0 <= first["bootstrap_p"] <= 1.0
    assert first["bootstrap_p"] < 0.05


def test_paired_bootstrap_reports_nan_for_empty_input():
    stats = summarize_paired([], repetitions=100, seed=42)
    assert stats["n"] == 0
    assert math.isnan(stats["mean"])
    assert math.isnan(stats["bootstrap_p"])


def test_paired_bootstrap_median_metric_is_robust_to_outliers():
    differences = [0.5, 0.6, 0.7, 1.0, 500.0]
    stats = summarize_paired(differences, repetitions=500, seed=42, metric="median")
    assert stats["mean"] > 50.0  # inflated by the outlier
    assert stats["median"] == 0.7
    assert stats["estimate"] == 0.7
    assert stats["ci_low"] <= stats["median"] <= stats["ci_high"]


def test_holm_adjustment_step_down():
    adjusted = holm_adjust([0.01, 0.04, 0.02])
    expected = np.array([0.03, 0.04, 0.04])
    assert np.allclose(adjusted, expected)


def test_image_channel_mean_baseline_shape():
    image = torch.rand(1, 3, 8, 8)
    baseline = image_channel_mean_baseline(image)
    assert baseline.shape == image.shape
    assert torch.allclose(baseline[0, 0], image[0, 0].mean())


def test_cache_requires_exact_protocol_identity_and_sample_id(tmp_path):
    identity = {
        "schema_version": 2,
        "config_sha256": "config",
        "implementation_hashes": {"runner": "hash"},
    }
    path = tmp_path / "abc.json"
    path.write_text(
        json.dumps(
            {
                "id": "abc",
                "per_operator": {"blur": {}},
                "map_metadata": {"gradcam": {}},
                "cache_identity": identity,
            }
        ),
        encoding="utf-8",
    )
    assert is_valid_cache(path, identity, "abc")
    assert not is_valid_cache(path, {**identity, "schema_version": 3}, "abc")
    assert not is_valid_cache(path, identity, "different")


def test_outcome_counts_unique_samples_not_method_rows():
    frame = pd.DataFrame(
        [
            {"id": sample_id, "method": method, "valid_for_ranking": True}
            for sample_id in ("a", "b")
            for method in ("transformer_attribution", "legrad", "gradcam", "rollout")
        ]
    )
    frame.loc[
        (frame["id"] == "b") & (frame["method"] == "rollout"),
        "valid_for_ranking",
    ] = False
    assert outcome_sample_counts(
        frame, ["transformer_attribution", "legrad", "gradcam"]
    ) == (2, 2, 0)
    frame.loc[
        (frame["id"] == "b") & (frame["method"] == "gradcam"),
        "valid_for_ranking",
    ] = False
    assert outcome_sample_counts(
        frame, ["transformer_attribution", "legrad", "gradcam"]
    ) == (2, 1, 1)
