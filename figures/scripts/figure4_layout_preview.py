"""Render a real-data layout preview for manuscript Figure 4.

This is a design preview, not the final publication bundle. It uses only the
two prespecified median-error TIF images, archived attribution maps and the
archived five-case target-switch correlations. No experimental statistic is
recalculated.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from PIL import Image
from scipy.stats import rankdata


SCRIPT_PATH = Path(__file__).resolve()
FIGURE_DIR = SCRIPT_PATH.parents[1]
PROJECT_DIR = SCRIPT_PATH.parents[2]
QA_DIR = FIGURE_DIR / "qa"

TRAIN_DIR = PROJECT_DIR / "data" / "pcam" / "train"
REFERENCE_MAP_DIR = PROJECT_DIR / "results" / "cross_model_comparison" / "maps"
GRADCAM_REFERENCE_DIR = PROJECT_DIR / "results" / "vit_gradcam" / "formal" / "maps"
PREDICTION_MAP_DIR = (
    PROJECT_DIR
    / "results"
    / "vit_gradcam"
    / "case_analysis"
    / "predicted_target_maps"
)
AGREEMENT_FILE = (
    PROJECT_DIR
    / "results"
    / "vit_gradcam"
    / "case_analysis"
    / "target_switch_agreement.csv"
)
REPORT_FILE = (
    PROJECT_DIR
    / "results"
    / "vit_gradcam"
    / "case_analysis"
    / "case_analysis_report.md"
)

CASES = (
    {
        "id": "a5a2dd085bafb481bbc8b1b76a5906dcb0508f6c",
        "row_label": "Median FN",
        "target_note": "PCam 1  |  ViT 0",
        "outcome": "FN",
    },
    {
        "id": "ccca40aa51a51201fa02b82af56263be4697a6e3",
        "row_label": "Median FP",
        "target_note": "PCam 0  |  ViT 1",
        "outcome": "FP",
    },
)

METHODS = (
    ("vit_rollout", "Attention Rollout"),
    ("vit_transformer_attribution", "Transformer Attribution"),
    ("vit_legrad", "LeGrad"),
    ("vit_gradcam", "ViT Grad-CAM"),
    ("vit_occlusion", "Patch Occlusion"),
)

REPORT_METHOD_KEYS = {
    "Rollout": "vit_rollout",
    "Transformer Attribution": "vit_transformer_attribution",
    "LeGrad": "vit_legrad",
    "Grad-CAM": "vit_gradcam",
    "Patch occlusion": "vit_occlusion",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_archived_means() -> dict[str, float]:
    """Read the recorded five-case means without recomputing them."""
    text = REPORT_FILE.read_text(encoding="utf-8")
    section_marker = "## Prediction-Target Error Diagnosis"
    if section_marker not in text:
        raise ValueError("Prediction-target summary section not found")
    section = text.split(section_marker, maxsplit=1)[1]
    section = section.split("\n## ", maxsplit=1)[0]

    means: dict[str, float] = {}
    for line in section.splitlines():
        if not line.startswith("|"):
            continue
        columns = [cell.strip() for cell in line.strip("|").split("|")]
        if not columns or columns[0] not in REPORT_METHOD_KEYS:
            continue
        if len(columns) != 4:
            raise ValueError(f"Unexpected target-switch summary row: {line}")
        means[REPORT_METHOD_KEYS[columns[0]]] = float(columns[-1])
    if set(means) != {method_key for method_key, _ in METHODS}:
        raise ValueError("The archived summary does not contain all five methods")
    return means


def rank_percentile(array: np.ndarray) -> np.ndarray:
    """Map one attribution array to within-map rank percentiles in [0, 1]."""
    values = np.asarray(array, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Attribution maps must be finite two-dimensional arrays")
    if np.ptp(values) == 0:
        raise ValueError("Constant maps are not valid for spatial-rank display")
    ranks = rankdata(values.ravel(), method="average")
    percentiles = (ranks - 1.0) / (ranks.size - 1.0)
    return percentiles.reshape(values.shape)


def load_case(case_id: str) -> dict[str, np.ndarray]:
    raw_path = TRAIN_DIR / f"{case_id}.tif"
    reference_path = REFERENCE_MAP_DIR / f"{case_id}.npz"
    gradcam_path = GRADCAM_REFERENCE_DIR / f"{case_id}.npz"
    prediction_path = PREDICTION_MAP_DIR / f"{case_id}.npz"
    for path in (raw_path, reference_path, gradcam_path, prediction_path):
        if not path.exists():
            raise FileNotFoundError(path)

    image = np.asarray(Image.open(raw_path).convert("RGB"))
    with np.load(reference_path) as reference, np.load(
        gradcam_path
    ) as gradcam_reference, np.load(prediction_path) as prediction:
        maps = {
            "image": image,
            "rollout": rank_percentile(reference["vit_rollout"]),
            "ta_reference": rank_percentile(
                reference["vit_transformer_attribution"]
            ),
            "ta_prediction": rank_percentile(
                prediction["vit_transformer_attribution"]
            ),
            "gradcam_reference": rank_percentile(gradcam_reference["vit_gradcam"]),
            "gradcam_prediction": rank_percentile(prediction["vit_gradcam"]),
        }

    # Attention Rollout is target-independent in this implementation.
    with np.load(reference_path) as reference, np.load(prediction_path) as prediction:
        if not np.allclose(
            reference["vit_rollout"], prediction["vit_rollout"], atol=1e-7
        ):
            raise ValueError(f"Unexpected target-dependent Rollout map for {case_id}")
    return maps


def plot_overlay(
    ax: plt.Axes,
    image: np.ndarray,
    heatmap: np.ndarray,
    *,
    show_contour: bool = True,
) -> None:
    height, width = image.shape[:2]
    ax.imshow(image, interpolation="nearest")
    ax.imshow(
        heatmap,
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        alpha=0.58,
        interpolation="bilinear",
        extent=(0, width, height, 0),
    )
    if show_contour:
        y = np.linspace(0, height, heatmap.shape[0])
        x = np.linspace(0, width, heatmap.shape[1])
        ax.contour(
            x,
            y,
            heatmap,
            levels=[0.75],
            colors="white",
            linewidths=0.55,
            alpha=0.90,
        )
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def make_figure(*, draft: bool = True) -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    # Full-width preview: 180 mm x 150 mm.
    fig = plt.figure(figsize=(7.0866, 5.9055), facecolor="white")
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.48, 1.00],
        left=0.18,
        right=0.97,
        top=0.83,
        bottom=0.10,
        hspace=0.36,
    )
    image_grid = outer[0].subgridspec(2, 6, wspace=0.045, hspace=0.13)

    column_titles = (
        "Original TIF",
        "Attention Rollout\n(same for both targets)",
        "Transformer Attribution\nPCam target",
        "Transformer Attribution\nViT prediction",
        "ViT Grad-CAM\nPCam target",
        "ViT Grad-CAM\nViT prediction",
    )
    image_axes: list[plt.Axes] = []

    for row_index, case in enumerate(CASES):
        case_data = load_case(str(case["id"]))
        panel_data: tuple[np.ndarray | None, ...] = (
            None,
            case_data["rollout"],
            case_data["ta_reference"],
            case_data["ta_prediction"],
            case_data["gradcam_reference"],
            case_data["gradcam_prediction"],
        )
        row_axes: list[plt.Axes] = []
        for column_index, heatmap in enumerate(panel_data):
            ax = fig.add_subplot(image_grid[row_index, column_index])
            row_axes.append(ax)
            image_axes.append(ax)
            if heatmap is None:
                ax.imshow(case_data["image"], interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
            else:
                plot_overlay(ax, case_data["image"], heatmap)
            if row_index == 0:
                ax.set_title(column_titles[column_index], fontsize=6.1, pad=5.0)

        left_box = row_axes[0].get_position()
        fig.text(
            left_box.x0 - 0.018,
            (left_box.y0 + left_box.y1) / 2,
            f"{case['row_label']}\n{case['target_note']}",
            ha="right",
            va="center",
            fontsize=6.4,
            linespacing=1.25,
            color="#202124",
        )

    fig.text(
        0.035,
        0.846,
        "a",
        fontsize=8.5,
        fontweight="bold",
        va="top",
    )

    # Add a compact, shared rank-percentile colour bar beneath the image plate.
    image_bottom = min(ax.get_position().y0 for ax in image_axes) - 0.033
    cax = fig.add_axes([0.415, image_bottom, 0.29, 0.012])
    gradient = np.linspace(0.0, 1.0, 256)[None, :]
    cax.imshow(gradient, aspect="auto", cmap="magma", vmin=0.0, vmax=1.0)
    cax.set_xticks([0, 255], ["low", "high"])
    cax.set_yticks([])
    cax.tick_params(axis="x", labelsize=5.8, length=0, pad=1.5)
    for spine in cax.spines.values():
        spine.set_visible(False)
    fig.text(
        0.405,
        image_bottom + 0.006,
        "Within-map rank",
        ha="right",
        va="center",
        fontsize=5.9,
        color="#4B5563",
    )
    fig.text(
        0.715,
        image_bottom + 0.006,
        "white contour: top 25%",
        ha="left",
        va="center",
        fontsize=5.9,
        color="#4B5563",
    )

    # Descriptive target-switch panel: archived five cases, no inferential CI.
    ax = fig.add_subplot(outer[1])
    agreement_rows = read_csv(AGREEMENT_FILE)
    archived_means = load_archived_means()
    y_positions = np.arange(len(METHODS))[::-1]
    outcome_style = {
        "FN": {"marker": "o", "face": "white", "edge": "#4B5563"},
        "FP": {"marker": "o", "face": "#92A8C7", "edge": "#4B6B93"},
    }

    for y, (method_key, _) in zip(y_positions, METHODS, strict=True):
        method_rows = [row for row in agreement_rows if row["method"] == method_key]
        if len(method_rows) != 5:
            raise ValueError(f"Expected five fixed cases for {method_key}")
        offsets = np.linspace(-0.12, 0.12, len(method_rows))
        for offset, row in zip(offsets, method_rows, strict=True):
            style = outcome_style[row["vit_outcome"]]
            ax.scatter(
                float(row["target_switch_spearman"]),
                y + offset,
                s=20,
                marker=style["marker"],
                facecolor=style["face"],
                edgecolor=style["edge"],
                linewidth=0.75,
                zorder=3,
            )
        archived_mean = archived_means[method_key]
        ax.scatter(
            archived_mean,
            y,
            s=35,
            marker="D",
            facecolor="#D98C45",
            edgecolor="#8B5527",
            linewidth=0.75,
            zorder=4,
        )
        ax.text(
            archived_mean + (0.045 if archived_mean < 0.84 else -0.045),
            y + 0.23,
            f"mean {archived_mean:.3f}",
            ha="left" if archived_mean < 0.84 else "right",
            va="center",
            fontsize=5.9,
            color="#8B5527",
        )

    ax.axvline(0.0, color="#70757A", linewidth=0.8, linestyle="--", zorder=1)
    ax.axvline(1.0, color="#D7DBE0", linewidth=0.65, zorder=0)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-0.55, len(METHODS) - 0.45)
    ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    ax.set_yticks(y_positions, [label for _, label in METHODS])
    ax.set_xlabel(
        "Spearman correlation: PCam target vs ViT prediction target",
        labelpad=5,
    )
    ax.tick_params(axis="y", length=0, pad=6)
    ax.tick_params(axis="x", length=3, width=0.7)
    ax.grid(axis="x", color="#ECEFF2", linewidth=0.55, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#555555")

    legend_handles = (
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="#4B5563",
            markersize=4.5,
            label="FN case",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="#92A8C7",
            markeredgecolor="#4B6B93",
            markersize=4.5,
            label="FP case",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            markerfacecolor="#D98C45",
            markeredgecolor="#8B5527",
            markersize=4.5,
            label="Archived mean",
        ),
    )
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.14),
        ncol=3,
        columnspacing=1.4,
        handletextpad=0.45,
        fontsize=6.0,
        frameon=False,
    )
    ax.text(
        -0.13,
        1.13,
        "b",
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="top",
    )
    ax.text(
        1.0,
        -0.29,
        "Five fixed error cases; descriptive only",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.9,
        color="#4B5563",
    )

    if draft:
        fig.text(
            0.5,
            0.965,
            "DRAFT LAYOUT PREVIEW — real archived cases and attribution maps",
            ha="center",
            va="top",
            fontsize=6.0,
            color="#9A5C1F",
        )
    fig.text(
        0.5,
        0.915 if draft else 0.952,
        "Explanation target changes spatial rankings in fixed ViT errors",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color="#202124",
    )
    fig.text(
        0.5,
        0.875 if draft else 0.900,
        "Highlighted areas are model-attribution regions, not pathological annotations",
        ha="center",
        va="center",
        fontsize=6.3,
        color="#4B5563",
    )
    return fig


def main() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    figure = make_figure()
    base = QA_DIR / "figure4_layout_preview"
    figure.savefig(base.with_suffix(".pdf"), facecolor="white", bbox_inches="tight")
    figure.savefig(base.with_suffix(".svg"), facecolor="white", bbox_inches="tight")
    figure.savefig(
        base.with_suffix(".png"),
        dpi=300,
        facecolor="white",
        bbox_inches="tight",
    )
    figure.savefig(
        base.with_suffix(".tiff"),
        dpi=600,
        facecolor="white",
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
