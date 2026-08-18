"""Generate formal Figure 4 from archived TIF, NPZ and CSV outputs.

The image plate uses two numerically prespecified median-error cases. The
quantitative panel transcribes five fixed-case Spearman correlations and their
archived descriptive means. No confidence interval or new experimental result
is calculated.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import figure4_layout_preview as layout


FIGURE_DIR = layout.FIGURE_DIR
PROJECT_DIR = layout.PROJECT_DIR
SOURCE_DATA_DIR = FIGURE_DIR / "source_data"
SELECTION_FILE = (
    PROJECT_DIR
    / "results"
    / "vit_gradcam"
    / "case_analysis"
    / "predicted_target_selection_manifest.csv"
)
METADATA_FILE = (
    PROJECT_DIR
    / "results"
    / "vit_gradcam"
    / "case_analysis"
    / "predicted_target_metadata.json"
)
FINAL_SIZE_INCHES = (7.0866, 5.9055)  # 180 mm x 150 mm

METHOD_DISPLAY = dict(layout.METHODS)
IMAGE_PANEL_SPECS = (
    {
        "display": "Original TIF",
        "target_role": "none",
        "directory": layout.TRAIN_DIR,
        "suffix": ".tif",
        "npz_key": "",
    },
    {
        "display": "Attention Rollout",
        "target_role": "target-independent",
        "directory": layout.REFERENCE_MAP_DIR,
        "suffix": ".npz",
        "npz_key": "vit_rollout",
    },
    {
        "display": "Transformer Attribution - PCam target",
        "target_role": "PCam target",
        "directory": layout.REFERENCE_MAP_DIR,
        "suffix": ".npz",
        "npz_key": "vit_transformer_attribution",
    },
    {
        "display": "Transformer Attribution - ViT prediction",
        "target_role": "ViT prediction",
        "directory": layout.PREDICTION_MAP_DIR,
        "suffix": ".npz",
        "npz_key": "vit_transformer_attribution",
    },
    {
        "display": "ViT Grad-CAM - PCam target",
        "target_role": "PCam target",
        "directory": layout.GRADCAM_REFERENCE_DIR,
        "suffix": ".npz",
        "npz_key": "vit_gradcam",
    },
    {
        "display": "ViT Grad-CAM - ViT prediction",
        "target_role": "ViT prediction",
        "directory": layout.PREDICTION_MAP_DIR,
        "suffix": ".npz",
        "npz_key": "vit_gradcam",
    },
)


def project_relative(path: Path) -> str:
    return path.relative_to(PROJECT_DIR).as_posix()


def load_and_validate_inputs() -> tuple[
    list[dict[str, str]],
    list[dict[str, str]],
    dict[str, float],
]:
    selection_rows = layout.read_csv(SELECTION_FILE)
    agreement_rows = layout.read_csv(layout.AGREEMENT_FILE)
    archived_means = layout.load_archived_means()
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))

    if len(selection_rows) != 5 or len({row["id"] for row in selection_rows}) != 5:
        raise ValueError("The target-switch analysis must contain five unique cases")
    if metadata.get("sample_count") != 5 or metadata.get("inferential") is not False:
        raise ValueError("The target-switch metadata must declare five descriptive cases")
    if set(metadata.get("sample_ids", [])) != {row["id"] for row in selection_rows}:
        raise ValueError("Selection manifest and metadata contain different case IDs")
    if len(agreement_rows) != 25:
        raise ValueError(f"Expected 25 method-case correlations, found {len(agreement_rows)}")
    if {row["id"] for row in agreement_rows} != {row["id"] for row in selection_rows}:
        raise ValueError("Agreement rows and selection manifest contain different cases")
    if any(
        row["ground_truth_map_constant"] != "False"
        or row["prediction_map_constant"] != "False"
        for row in agreement_rows
    ):
        raise ValueError("Figure 4 requires all 25 target-switch rankings to be defined")

    method_keys = {method_key for method_key, _ in layout.METHODS}
    for case_id in {row["id"] for row in selection_rows}:
        case_rows = [row for row in agreement_rows if row["id"] == case_id]
        if len(case_rows) != 5 or {row["method"] for row in case_rows} != method_keys:
            raise ValueError(f"Incomplete five-method comparison for {case_id}")

    outcomes = [row["vit_outcome"] for row in selection_rows]
    if outcomes.count("FN") != 1 or outcomes.count("FP") != 4:
        raise ValueError("The fixed set must contain one FN and four FP cases")

    selection_by_id = {row["id"]: row for row in selection_rows}
    for case in layout.CASES:
        row = selection_by_id[str(case["id"])]
        if row["case_role"] != "median" or row["vit_outcome"] != case["outcome"]:
            raise ValueError(f"Unexpected image-plate selection for {case['id']}")
        layout.load_case(str(case["id"]))

    return selection_rows, agreement_rows, archived_means


def write_traceability_bundle(
    selection_rows: list[dict[str, str]],
    agreement_rows: list[dict[str, str]],
    archived_means: dict[str, float],
) -> None:
    SOURCE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    selection_by_id = {row["id"]: row for row in selection_rows}

    target_switch_path = SOURCE_DATA_DIR / "figure4_target_switch_source_data.csv"
    target_fields = [
        "figure",
        "panel",
        "record_type",
        "image_id",
        "outcome",
        "case_role",
        "selection_rule",
        "method",
        "method_display",
        "pcam_target",
        "vit_prediction_target",
        "target_switch_spearman",
        "archived_five_case_mean",
        "source_file",
        "row_filter",
        "display_transform",
    ]
    target_rows: list[dict[str, str | float]] = []
    for row in agreement_rows:
        selection = selection_by_id[row["id"]]
        target_rows.append(
            {
                "figure": "Figure 4",
                "panel": "b",
                "record_type": "fixed-case correlation",
                "image_id": row["id"],
                "outcome": row["vit_outcome"],
                "case_role": selection["case_role"],
                "selection_rule": selection["selection_rule"],
                "method": row["method"],
                "method_display": METHOD_DISPLAY[row["method"]],
                "pcam_target": row["ground_truth_target"],
                "vit_prediction_target": row["prediction_target"],
                "target_switch_spearman": row["target_switch_spearman"],
                "archived_five_case_mean": "",
                "source_file": project_relative(layout.AGREEMENT_FILE),
                "row_filter": f"id={row['id']}; method={row['method']}",
                "display_transform": "recorded value plotted without transformation",
            }
        )
    for method_key, method_display in layout.METHODS:
        target_rows.append(
            {
                "figure": "Figure 4",
                "panel": "b",
                "record_type": "archived descriptive mean",
                "image_id": "",
                "outcome": "1 FN and 4 FP",
                "case_role": "five fixed errors",
                "selection_rule": "recorded numerical selection rules",
                "method": method_key,
                "method_display": method_display,
                "pcam_target": "case-specific",
                "vit_prediction_target": "case-specific",
                "target_switch_spearman": "",
                "archived_five_case_mean": archived_means[method_key],
                "source_file": project_relative(layout.REPORT_FILE),
                "row_filter": (
                    "Prediction-Target Error Diagnosis; method=" + method_display
                ),
                "display_transform": "archived mean transcribed; no CI calculated",
            }
        )
    with target_switch_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=target_fields)
        writer.writeheader()
        writer.writerows(target_rows)

    image_path = SOURCE_DATA_DIR / "figure4_image_plate_source_data.csv"
    image_fields = [
        "figure",
        "panel",
        "image_id",
        "outcome",
        "case_role",
        "selection_rule",
        "pcam_target",
        "vit_prediction",
        "display_column",
        "target_role",
        "source_file",
        "npz_key",
        "display_transform",
    ]
    image_rows: list[dict[str, str]] = []
    for case in layout.CASES:
        case_id = str(case["id"])
        selection = selection_by_id[case_id]
        for specification in IMAGE_PANEL_SPECS:
            source_path = Path(specification["directory"]) / (
                case_id + str(specification["suffix"])
            )
            image_rows.append(
                {
                    "figure": "Figure 4",
                    "panel": "a",
                    "image_id": case_id,
                    "outcome": selection["vit_outcome"],
                    "case_role": selection["case_role"],
                    "selection_rule": selection["selection_rule"],
                    "pcam_target": selection["label"],
                    "vit_prediction": selection["vit_prediction"],
                    "display_column": str(specification["display"]),
                    "target_role": str(specification["target_role"]),
                    "source_file": project_relative(source_path),
                    "npz_key": str(specification["npz_key"]),
                    "display_transform": (
                        "unaltered RGB" if not specification["npz_key"] else
                        "overlay of within-map rank percentile; magma; alpha=0.58; "
                        "white contour at top 25%; bilinear display interpolation"
                    ),
                }
            )
    with image_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=image_fields)
        writer.writeheader()
        writer.writerows(image_rows)

    mapping_path = SOURCE_DATA_DIR / "figure4_panel_source_map.csv"
    mapping_fields = [
        "figure",
        "panel",
        "claim",
        "source_file",
        "row_filter",
        "n",
        "estimand",
        "display_transform",
        "limitation",
    ]
    mapping_rows = [
        {
            "figure": "Figure 4",
            "panel": "a - fixed real cases",
            "claim": (
                "Changing the class target changes spatial rankings for class-aware "
                "methods, while target-independent Rollout remains unchanged."
            ),
            "source_file": (
                project_relative(SELECTION_FILE)
                + "; archived TIF and NPZ files listed in image source data"
            ),
            "row_filter": "case_role=median; outcomes FN and FP",
            "n": "2 prespecified cases",
            "estimand": "none; spatial-rank illustration",
            "display_transform": (
                "within-map percentile overlay and top-25% contour; original TIF unaltered"
            ),
            "limitation": (
                "Model-attribution regions only; no pathology annotation, tumour mask, "
                "population estimate or cross-method magnitude comparison."
            ),
        },
        {
            "figure": "Figure 4",
            "panel": "b - target-switch agreement",
            "claim": (
                "Reference-versus-prediction-target spatial agreement varies by method "
                "in the five fixed errors."
            ),
            "source_file": (
                project_relative(layout.AGREEMENT_FILE)
                + "; "
                + project_relative(layout.REPORT_FILE)
            ),
            "row_filter": "all 25 fixed method-case comparisons",
            "n": "5 fixed error cases (1 FN, 4 FP)",
            "estimand": (
                "case-level Spearman correlation and archived descriptive five-case mean"
            ),
            "display_transform": "recorded correlations; no confidence interval",
            "limitation": (
                "Descriptive selected-case diagnosis only; not a population estimate "
                "and not evidence that either target-specific map is medically correct."
            ),
        },
    ]
    with mapping_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=mapping_fields)
        writer.writeheader()
        writer.writerows(mapping_rows)


def export_figure(fig: plt.Figure) -> None:
    # Repeat final-size and editable-text settings in the formal entry point.
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig.set_size_inches(7.0866, 5.9055)
    base = FIGURE_DIR / "figure4_target_dependence"
    metadata = {
        "Title": "Figure 4 - Explanation-target dependence in fixed ViT errors",
        "Subject": "Real attribution maps and archived target-switch correlations",
    }
    fig.savefig(base.with_suffix(".pdf"), facecolor="white", metadata=metadata)
    fig.savefig(base.with_suffix(".svg"), facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(
        base.with_suffix(".tiff"),
        dpi=600,
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )


def main() -> None:
    selection_rows, agreement_rows, archived_means = load_and_validate_inputs()
    write_traceability_bundle(selection_rows, agreement_rows, archived_means)
    figure = layout.make_figure(draft=False)
    export_figure(figure)
    plt.close(figure)


if __name__ == "__main__":
    main()
