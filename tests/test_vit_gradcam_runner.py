import math

import pandas as pd

from run_vit_gradcam import (
    annotate_payload_quality,
    select_balanced_pilot,
    select_sanity_cases,
    vit_outcome,
)


def test_vit_outcome_uses_label_and_vit_prediction():
    assert vit_outcome(1, 0) == "FN"
    assert vit_outcome(0, 1) == "FP"
    assert vit_outcome(1, 1) == "TP"
    assert vit_outcome(0, 0) == "TN"


def test_balanced_pilot_selection_is_fixed_and_balanced():
    rows = []
    for outcome, label, prediction in (
        ("FN", 1, 0),
        ("FP", 0, 1),
        ("TP", 1, 1),
        ("TN", 0, 0),
    ):
        for index in range(8):
            rows.append(
                {
                    "id": f"{outcome.lower()}-{index}",
                    "label": label,
                    "vit_prediction": prediction,
                }
            )
    cohort = pd.DataFrame(rows)

    first = select_balanced_pilot(cohort, samples_per_outcome=3, seed=42)
    second = select_balanced_pilot(cohort, samples_per_outcome=3, seed=42)

    assert first["id"].tolist() == second["id"].tolist()
    assert first["vit_outcome"].value_counts().to_dict() == {
        "FN": 3,
        "FP": 3,
        "TP": 3,
        "TN": 3,
    }


def test_constant_gradcam_map_is_excluded_from_ranking_metrics():
    payload = {
        "spatial": {"finite": True, "constant": True},
        "agreement": [{"spearman": 0.5, "topk_iou": 0.25}],
        "deletion": [
            {
                "method": "gradcam",
                "deletion_auc": 0.4,
                "faithfulness_gain": 0.1,
                "score_drop_at_0.1": 0.2,
                "score_drop_at_0.25": 0.3,
            },
            {"method": "random", "deletion_auc": 0.5},
        ],
    }

    result = annotate_payload_quality(payload)

    assert result["spatial"]["valid_for_ranking"] is False
    assert math.isnan(result["agreement"][0]["spearman"])
    assert math.isnan(result["agreement"][0]["topk_iou"])
    assert math.isnan(result["deletion"][0]["faithfulness_gain"])
    assert result["deletion"][1]["deletion_auc"] == 0.5


def test_sanity_selection_reuses_first_case_from_each_stratum():
    cohort = pd.DataFrame(
        {
            "id": ["a0", "a1", "b0", "b1", "c0"],
            "stratum": ["a", "a", "b", "b", "c"],
        }
    )

    selected = select_sanity_cases(cohort, sample_count=2)

    assert selected["id"].tolist() == ["a0", "b0"]
