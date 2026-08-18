"""Generate Figure 3 from the archived Attention Rollout faithfulness result.

The script directly transcribes the recorded mean, bootstrap interval and
sample size. It does not rerun deletion, bootstrap resampling or any other
statistical analysis.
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

SOURCE_FILE = (
    PROJECT_DIR
    / "results"
    / "cross_model_comparison"
    / "faithfulness_summary.csv"
)
ROW_FILTER = {
    "model": "vit",
    "method": "rollout",
    "comparison_group": "all",
    "metric": "mean_faithfulness_gain",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def project_relative(path: Path) -> str:
    return path.relative_to(PROJECT_DIR).as_posix()


def load_recorded_result() -> dict[str, float | int]:
    rows = read_csv(SOURCE_FILE)
    selected = [
        row
        for row in rows
        if all(row.get(column) == value for column, value in ROW_FILTER.items())
    ]
    if len(selected) != 1:
        raise ValueError(
            f"Expected exactly one Attention Rollout row, found {len(selected)}"
        )

    row = selected[0]
    result: dict[str, float | int] = {
        "estimate": float(row["estimate"]),
        "ci_low": float(row["ci_low"]),
        "ci_high": float(row["ci_high"]),
        "n": int(row["n"]),
    }
    if result["n"] != 381:
        raise ValueError(f"Expected the prespecified Rollout cohort n=381, found {result['n']}")
    if not (
        float(result["ci_low"])
        <= float(result["estimate"])
        <= float(result["ci_high"])
    ):
        raise ValueError("The recorded estimate is outside its confidence interval")
    if not (float(result["ci_low"]) < 0.0 < float(result["ci_high"])):
        raise ValueError("The archived Rollout confidence interval should span zero")
    return result


def write_traceability_bundle(result: dict[str, float | int]) -> None:
    SOURCE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    row_filter_text = "; ".join(f"{key}={value}" for key, value in ROW_FILTER.items())

    source_data_path = SOURCE_DATA_DIR / "figure3_rollout_faithfulness_source_data.csv"
    source_fields = [
        "figure",
        "panel",
        "model",
        "method",
        "metric",
        "estimate",
        "ci_low",
        "ci_high",
        "n",
        "source_file",
        "row_filter",
        "display_transform",
    ]
    source_row = {
        "figure": "Figure 3",
        "panel": "single panel",
        "model": "ViT-B/16",
        "method": "Attention Rollout",
        "metric": "mean faithfulness gain",
        "estimate": result["estimate"],
        "ci_low": result["ci_low"],
        "ci_high": result["ci_high"],
        "n": result["n"],
        "source_file": project_relative(SOURCE_FILE),
        "row_filter": row_filter_text,
        "display_transform": "horizontal bar; recorded 95% CI; annotation rounded to 6 decimals",
    }
    with source_data_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=source_fields)
        writer.writeheader()
        writer.writerow(source_row)

    mapping_path = SOURCE_DATA_DIR / "figure3_panel_source_map.csv"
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
        "figure": "Figure 3",
        "panel": "single panel - Rollout faithfulness",
        "claim": (
            "Attention Rollout did not outperform its matched random deletion order "
            "under the prespecified reference-class deletion protocol."
        ),
        "source_file": project_relative(SOURCE_FILE),
        "row_filter": row_filter_text,
        "n": result["n"],
        "estimand": (
            "mean random-order deletion-curve AUC minus explanation-ranked "
            "deletion-curve AUC"
        ),
        "display_transform": (
            "bar anchored at zero with the archived 95% bootstrap CI; values "
            "rounded to 6 decimals for display only"
        ),
        "limitation": (
            "Single-method perturbation test; not classification ROC AUC, medical "
            "correctness or evidence that ViT-B/16 lacks spatial information."
        ),
    }
    with mapping_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=mapping_fields)
        writer.writeheader()
        writer.writerow(mapping_row)


def make_figure(result: dict[str, float | int]) -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 7.0,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    # Fixed full-manuscript width: 180 mm x 67 mm.
    fig, ax = plt.subplots(figsize=(7.0866, 2.6378), facecolor="white")
    fig.subplots_adjust(left=0.25, right=0.82, top=0.65, bottom=0.25)

    estimate = float(result["estimate"])
    ci_low = float(result["ci_low"])
    ci_high = float(result["ci_high"])

    ax.barh(
        [0.0],
        [estimate],
        height=0.48,
        left=0.0,
        color="#DDA66A",
        edgecolor="#B16C2E",
        linewidth=0.8,
        zorder=2,
    )
    ax.errorbar(
        estimate,
        0.0,
        xerr=np.array([[estimate - ci_low], [ci_high - estimate]]),
        fmt="o",
        markersize=4.5,
        markerfacecolor="#D98C45",
        markeredgecolor="#8B5527",
        markeredgewidth=0.9,
        ecolor="#6B4B32",
        elinewidth=1.3,
        capsize=3.0,
        capthick=0.9,
        zorder=4,
    )
    ax.axvline(0.0, color="#52575C", linewidth=0.9, linestyle="--", zorder=1)

    ax.set_xlim(-0.007, 0.006)
    ax.set_ylim(-0.65, 0.65)
    ax.set_xticks([-0.006, -0.004, -0.002, 0.000, 0.002, 0.004, 0.006])
    ax.set_yticks([0.0], ["Attention Rollout"])
    ax.set_xlabel(
        "Faithfulness gain (deletion-curve AUC difference; not ROC AUC)",
        labelpad=6,
    )
    ax.tick_params(axis="y", length=0, pad=9)
    ax.tick_params(axis="x", length=3, width=0.7, color="#555555")
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.6, zorder=0)

    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#555555")

    ax.text(
        0.0,
        0.47,
        "Same as random order",
        ha="center",
        va="bottom",
        fontsize=6.2,
        color="#4B5563",
    )
    ax.text(
        1.05,
        0.0,
        f"{estimate:.6f}\n[{ci_low:.6f}, {ci_high:.6f}]",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=6.8,
        linespacing=1.35,
        color="#202124",
        clip_on=False,
    )
    ax.text(
        1.05,
        0.42,
        "Mean [95% CI]",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        fontsize=6.5,
        fontweight="bold",
        color="#202124",
        clip_on=False,
    )

    fig.text(
        0.5,
        0.91,
        "Attention Rollout under matched random deletion",
        ha="center",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color="#202124",
    )
    fig.text(
        0.5,
        0.80,
        "Prespecified spatial cohort (n = 381); mean and recorded 95% bootstrap CI",
        ha="center",
        va="center",
        fontsize=6.6,
        color="#4B5563",
    )
    return fig


def export_figure(fig: plt.Figure) -> None:
    base = FIGURE_DIR / "figure3_rollout_faithfulness"
    metadata = {
        "Title": "Figure 3 - Attention Rollout under matched random deletion",
        "Subject": "Recorded mean faithfulness gain and 95% bootstrap interval",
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
    result = load_recorded_result()
    write_traceability_bundle(result)
    figure = make_figure(result)
    export_figure(figure)
    plt.close(figure)


if __name__ == "__main__":
    main()
