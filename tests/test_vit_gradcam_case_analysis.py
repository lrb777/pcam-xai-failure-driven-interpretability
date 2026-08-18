import pandas as pd

from analyze_vit_gradcam_cases import (
    OUTCOME_ORDER,
    fixed_error_selection,
    select_fixed_cases,
)


def test_fixed_case_selection_is_deterministic_and_uses_declared_rules():
    rows = []
    for outcome in OUTCOME_ORDER:
        for index in range(5):
            rows.append(
                {
                    "id": f"{outcome.lower()}-{index}",
                    "vit_outcome": outcome,
                    "vit_gradcam_gain": float(index),
                    "mean_classaware_spearman": float(index),
                }
            )
    frame = pd.DataFrame(rows)

    first = select_fixed_cases(frame)
    second = select_fixed_cases(frame)

    pd.testing.assert_frame_equal(first, second)
    medians = first[first["panel"] == "outcome_medians"]
    assert medians["id"].tolist() == ["fn-2", "fp-2", "tp-2", "tn-2"]
    fp = first[first["panel"] == "fp_spectrum"].sort_values("panel_order")
    assert fp["case_role"].tolist() == [
        "lower_decile",
        "median",
        "upper_decile",
        "lowest_classaware_agreement",
    ]
    assert fp["id"].tolist() == ["fp-0", "fp-2", "fp-4", "fp-1"]
    assert first["id"].nunique() == 7


def test_prediction_target_selection_contains_only_fixed_fn_and_fp_errors():
    rows = []
    for outcome, label, prediction in (
        ("FN", 1, 0),
        ("FP", 0, 1),
        ("TP", 1, 1),
        ("TN", 0, 0),
    ):
        for index in range(5):
            rows.append(
                {
                    "id": f"{outcome.lower()}-{index}",
                    "vit_outcome": outcome,
                    "vit_gradcam_gain": float(index),
                    "mean_classaware_spearman": float(index),
                    "label": label,
                    "vit_prediction": prediction,
                }
            )
    frame = pd.DataFrame(rows)
    selection = select_fixed_cases(frame)

    errors = fixed_error_selection(selection, frame)

    assert errors["vit_outcome"].tolist() == ["FN", "FP", "FP", "FP", "FP"]
    assert errors["id"].nunique() == 5
    assert (errors["label"] != errors["vit_prediction"]).all()
