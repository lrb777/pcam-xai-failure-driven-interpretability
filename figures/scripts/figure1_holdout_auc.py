"""Generate Figure 1 from the recorded holdout ROC AUC summaries.

This script reads existing experiment outputs and does not recompute ROC AUC,
bootstrap intervals, or the paired model difference.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_PATH = Path(__file__).resolve()
FIGURE_DIR = SCRIPT_PATH.parents[1]
MANUSCRIPT_DIR = SCRIPT_PATH.parents[2]
PROJECT_DIR = SCRIPT_PATH.parents[2]
SOURCE_DATA_DIR = FIGURE_DIR / "source_data"

METRICS_FILE = (
    PROJECT_DIR
    / "results"
    / "cross_model_comparison"
    / "performance_metrics.csv"
)
MODEL_STYLE = {
    "resnet": {"label": "ResNet-50", "colour": "#3B6FB6"},
    "vit": {"label": "ViT-B/16", "colour": "#D98C45"},
}


def project_relative(path: Path) -> str:
    return path.relative_to(PROJECT_DIR).as_posix()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def select_unique(
    rows: list[dict[str, str]], *, source: Path, **filters: str
) -> dict[str, str]:
    selected = [
        row
        for row in rows
        if all(row.get(column) == value for column, value in filters.items())
    ]
    if len(selected) != 1:
        raise ValueError(
            f"Expected one row in {source} for {filters}, found {len(selected)}"
        )
    return selected[0]


def as_summary(row: dict[str, str]) -> dict[str, float | int]:
    return {
        "estimate": float(row["estimate"]),
        "ci_low": float(row["ci_low"]),
        "ci_high": float(row["ci_high"]),
        "n": int(row["n"]),
    }


def load_recorded_results() -> dict[str, dict[str, float | int]]:
    metric_rows = read_csv(METRICS_FILE)

    models: dict[str, dict[str, float | int]] = {}
    for model in ("resnet", "vit"):
        row = select_unique(
            metric_rows,
            source=METRICS_FILE,
            split="holdout",
            model=model,
            metric="auc",
        )
        models[model] = as_summary(row)

    recorded_n = {int(values["n"]) for values in models.values()}
    if recorded_n != {5000}:
        raise ValueError(f"Figure 1 requires n=5000 for both models; found {sorted(recorded_n)}")

    for name, values in models.items():
        low = float(values["ci_low"])
        estimate = float(values["estimate"])
        high = float(values["ci_high"])
        if not low <= estimate <= high:
            raise ValueError(f"Invalid recorded interval ordering for {name}")

    return models


def write_source_data(models: dict[str, dict[str, float | int]]) -> None:
    SOURCE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    source_data_file = SOURCE_DATA_DIR / "figure1_holdout_auc_source_data.csv"
    fields = [
        "figure",
        "panel",
        "record_type",
        "model_or_contrast",
        "estimate",
        "ci_low",
        "ci_high",
        "n",
        "source_file",
        "row_filter",
        "display_transform",
    ]
    rows = []
    for model in ("resnet", "vit"):
        values = models[model]
        rows.append(
            {
                "figure": "Figure 1",
                "panel": "single panel",
                "record_type": "model ROC AUC",
                "model_or_contrast": MODEL_STYLE[model]["label"],
                "estimate": values["estimate"],
                "ci_low": values["ci_low"],
                "ci_high": values["ci_high"],
                "n": values["n"],
                "source_file": project_relative(METRICS_FILE),
                "row_filter": f"split=holdout; model={model}; metric=auc",
                "display_transform": "rounded to 6 decimals for annotation only",
            }
        )
    with source_data_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    mapping_file = SOURCE_DATA_DIR / "figure1_panel_source_map.csv"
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
            "figure": "Figure 1",
            "panel": "single panel - model estimates",
            "claim": "ResNet-50 had higher holdout ROC AUC than ViT-B/16 in the fixed image-level comparison.",
            "source_file": project_relative(METRICS_FILE),
            "row_filter": "split=holdout; metric=auc; model in {resnet, vit}",
            "n": "5000",
            "estimand": "ROC AUC for the PCam reference label on the fixed holdout",
            "display_transform": "point and reported 95% bootstrap CI; values rounded to 6 decimals for annotation",
            "limitation": "Image-level holdout only; no patient-, source-slide-, external-cohort, or clinical generalisation.",
        },
    ]
    with mapping_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=mapping_fields)
        writer.writeheader()
        writer.writerows(mapping_rows)


def make_figure(models: dict[str, dict[str, float | int]]) -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    # Fixed export size: 180 mm x 58 mm (full manuscript width).
    fig, ax = plt.subplots(figsize=(7.0866, 2.2835), facecolor="white")
    fig.subplots_adjust(left=0.19, right=0.62, top=0.72, bottom=0.23)

    order = ["resnet", "vit"]
    y_positions = np.array([1.0, 0.0])
    for model, y in zip(order, y_positions, strict=True):
        values = models[model]
        estimate = float(values["estimate"])
        ci_low = float(values["ci_low"])
        ci_high = float(values["ci_high"])
        ax.errorbar(
            estimate,
            y,
            xerr=np.array([[estimate - ci_low], [ci_high - estimate]]),
            fmt="o",
            markersize=5.2,
            markerfacecolor=MODEL_STYLE[model]["colour"],
            markeredgecolor="white",
            markeredgewidth=0.6,
            ecolor=MODEL_STYLE[model]["colour"],
            elinewidth=1.4,
            capsize=3.0,
            capthick=1.0,
            zorder=3,
        )
        ax.text(
            1.11,
            y,
            f"{estimate:.6f} [{ci_low:.6f}, {ci_high:.6f}]",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=7.0,
            color="#202124",
            clip_on=False,
        )

    ax.set_xlim(0.95, 1.00)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xticks(np.arange(0.95, 1.001, 0.01))
    ax.set_yticks(y_positions, [MODEL_STYLE[model]["label"] for model in order])
    ax.set_xlabel("Holdout ROC AUC", labelpad=5)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=3, width=0.7, color="#555555")
    ax.grid(axis="x", color="#E2E5E9", linewidth=0.65, zorder=0)

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#555555")

    fig.text(
        0.50,
        0.88,
        "Fixed image-level holdout (n = 5,000)",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color="#202124",
    )
    fig.text(
        0.67,
        0.73,
        "ROC AUC [95% CI]",
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="#202124",
    )

    return fig


def export_figure(fig: plt.Figure) -> None:
    base = FIGURE_DIR / "figure1_holdout_auc"
    metadata = {
        "Title": "Figure 1 - Fixed image-level holdout ROC AUC",
        "Subject": "Recorded ROC AUC estimates, bootstrap intervals, and paired difference",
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
    models = load_recorded_results()
    write_source_data(models)
    figure = make_figure(models)
    export_figure(figure)
    plt.close(figure)


if __name__ == "__main__":
    main()
