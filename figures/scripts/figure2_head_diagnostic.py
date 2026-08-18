"""Generate Figure 2 from recorded frozen-representation head diagnostics.

The script transcribes archived ROC AUC estimates and bootstrap intervals. It
does not refit a classifier or recompute any statistic.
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
PROJECT_DIR = SCRIPT_PATH.parents[2]
SOURCE_DATA_DIR = FIGURE_DIR / "source_data"

METRICS_FILE = (
    PROJECT_DIR
    / "results"
    / "cross_model_comparison"
    / "representation_head_metrics.csv"
)

ROWS = (
    {
        "backbone": "vit",
        "head": "checkpoint_head",
        "display_label": "ViT-B/16\nCheckpoint head",
        "source_label": "ViT-B/16, checkpoint head",
        "colour": "#D98C45",
        "marker": "o",
        "filled": False,
    },
    {
        "backbone": "vit",
        "head": "logistic_regression",
        "display_label": "ViT-B/16\nLogistic head",
        "source_label": "ViT-B/16, logistic-regression head",
        "colour": "#D98C45",
        "marker": "D",
        "filled": True,
    },
    {
        "backbone": "resnet",
        "head": "logistic_regression",
        "display_label": "ResNet-50\nLogistic head",
        "source_label": "ResNet-50, logistic-regression head",
        "colour": "#3B6FB6",
        "marker": "D",
        "filled": True,
    },
)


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


def project_relative(path: Path) -> str:
    return path.relative_to(PROJECT_DIR).as_posix()


def load_recorded_results() -> list[dict[str, float | int | str | bool]]:
    source_rows = read_csv(METRICS_FILE)
    records: list[dict[str, float | int | str | bool]] = []

    for specification in ROWS:
        source = select_unique(
            source_rows,
            source=METRICS_FILE,
            backbone=str(specification["backbone"]),
            head=str(specification["head"]),
            metric="auc",
        )
        record: dict[str, float | int | str | bool] = {
            **specification,
            "estimate": float(source["estimate"]),
            "ci_low": float(source["ci_low"]),
            "ci_high": float(source["ci_high"]),
            "n": int(source["n"]),
        }
        if int(record["n"]) != 5000:
            raise ValueError(
                f"Figure 2 requires n=5000 for {record['source_label']}; "
                f"found {record['n']}"
            )
        if not (
            float(record["ci_low"])
            <= float(record["estimate"])
            <= float(record["ci_high"])
        ):
            raise ValueError(f"Invalid recorded interval for {record['source_label']}")
        records.append(record)

    return records


def write_traceability_bundle(
    records: list[dict[str, float | int | str | bool]],
) -> None:
    SOURCE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    source_file = SOURCE_DATA_DIR / "figure2_head_diagnostic_source_data.csv"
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
    source_rows = []
    for record in records:
        source_rows.append(
            {
                "figure": "Figure 2",
                "panel": "single panel",
                "record_type": "holdout ROC AUC",
                "model_or_contrast": record["source_label"],
                "estimate": record["estimate"],
                "ci_low": record["ci_low"],
                "ci_high": record["ci_high"],
                "n": record["n"],
                "source_file": project_relative(METRICS_FILE),
                "row_filter": (
                    f"backbone={record['backbone']}; head={record['head']}; metric=auc"
                ),
                "display_transform": "rounded to 6 decimals for annotation only",
            }
        )
    with source_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(source_rows)

    mapping_file = SOURCE_DATA_DIR / "figure2_panel_source_map.csv"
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
    mapping_row = {
        "figure": "Figure 2",
        "panel": "single panel - classifier-head diagnostic",
        "claim": (
            "A logistic-regression head modestly improved ViT-B/16 holdout ROC AUC, "
            "but ViT-B/16 remained below ResNet-50 under the common diagnostic head."
        ),
        "source_file": project_relative(METRICS_FILE),
        "row_filter": (
            "metric=auc; (vit, checkpoint_head); (vit, logistic_regression); "
            "(resnet, logistic_regression)"
        ),
        "n": "5000 per displayed row",
        "estimand": "ROC AUC for the PCam reference label on the fixed holdout",
        "display_transform": (
            "point and reported 95% bootstrap CI; values rounded to 6 decimals"
        ),
        "limitation": (
            "Diagnostic frozen-representation comparison only; no unique causal "
            "mechanism or patient-, source-slide-, external-cohort, or clinical generalisation."
        ),
    }
    with mapping_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=mapping_fields)
        writer.writeheader()
        writer.writerow(mapping_row)


def make_figure(
    records: list[dict[str, float | int | str | bool]],
) -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 7.0,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    # Fixed export size: 180 mm x 67 mm (full manuscript width).
    fig, ax = plt.subplots(figsize=(7.0866, 2.6378), facecolor="white")
    fig.subplots_adjust(left=0.235, right=0.62, top=0.68, bottom=0.22)

    y_positions = np.array([2.0, 1.0, 0.0])
    for record, y in zip(records, y_positions, strict=True):
        estimate = float(record["estimate"])
        ci_low = float(record["ci_low"])
        ci_high = float(record["ci_high"])
        colour = str(record["colour"])
        filled = bool(record["filled"])

        ax.errorbar(
            estimate,
            y,
            xerr=np.array([[estimate - ci_low], [ci_high - estimate]]),
            fmt=str(record["marker"]),
            markersize=5.2,
            markerfacecolor=colour if filled else "white",
            markeredgecolor=colour,
            markeredgewidth=1.0,
            ecolor=colour,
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
    ax.set_ylim(-0.55, 2.55)
    ax.set_xticks(np.arange(0.95, 1.001, 0.01))
    ax.set_yticks(y_positions, [str(record["display_label"]) for record in records])
    ax.set_xlabel("Holdout ROC AUC", labelpad=5)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=3, width=0.7, color="#555555")
    ax.grid(axis="x", color="#E2E5E9", linewidth=0.65, zorder=0)

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#555555")

    fig.text(
        0.50,
        0.91,
        "Frozen-representation classifier-head diagnostic",
        ha="center",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color="#202124",
    )
    fig.text(
        0.50,
        0.81,
        "Fixed image-level holdout (n = 5,000 per row)",
        ha="center",
        va="center",
        fontsize=6.7,
        color="#4B5563",
    )
    fig.text(
        0.67,
        0.68,
        "ROC AUC [95% CI]",
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="#202124",
    )
    return fig


def export_figure(fig: plt.Figure) -> None:
    base = FIGURE_DIR / "figure2_head_diagnostic"
    metadata = {
        "Title": "Figure 2 - Frozen-representation classifier-head diagnostic",
        "Subject": "Recorded holdout ROC AUC estimates and bootstrap intervals",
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
    records = load_recorded_results()
    write_traceability_bundle(records)
    figure = make_figure(records)
    export_figure(figure)
    plt.close(figure)


if __name__ == "__main__":
    main()
