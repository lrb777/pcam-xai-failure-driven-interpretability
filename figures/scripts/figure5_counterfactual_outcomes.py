"""Generate Figure 5 from archived FP/FN hotspot-intervention summaries.

The script transcribes the primary top-25% blur targeted-advantage means,
recorded confidence intervals and actual valid sample sizes. It does not rerun
interventions, random controls or bootstrap resampling.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


SCRIPT_PATH = Path(__file__).resolve()
FIGURE_DIR = SCRIPT_PATH.parents[1]
PROJECT_DIR = SCRIPT_PATH.parents[2]
SOURCE_DATA_DIR = FIGURE_DIR / "source_data"

SOURCE_FILE = (
    PROJECT_DIR
    / "results"
    / "counterfactual_intervention"
    / "formal"
    / "summary_by_method.csv"
)

METHODS = (
    ("transformer_attribution", "Transformer Attribution"),
    ("legrad", "LeGrad"),
    ("gradcam", "ViT Grad-CAM"),
    ("occlusion", "Patch Occlusion"),
    ("rollout", "Attention Rollout"),
)
OUTCOMES = ("FP", "FN")

OUTCOME_STYLE = {
    "FP": {
        "face": "#78A8A2",
        "edge": "#3F716C",
        "hatch": "",
    },
    "FN": {
        "face": "#A990BC",
        "edge": "#6D547F",
        "hatch": "///",
    },
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def project_relative(path: Path) -> str:
    return path.relative_to(PROJECT_DIR).as_posix()


def load_recorded_results() -> list[dict[str, str | float | int]]:
    rows = read_csv(SOURCE_FILE)
    selected = [
        row
        for row in rows
        if row["operator"] == "blur" and row["outcome"] in OUTCOMES
    ]
    expected_pairs = {
        (method_key, outcome) for method_key, _ in METHODS for outcome in OUTCOMES
    }
    selected_pairs = {(row["method"], row["outcome"]) for row in selected}
    if len(selected) != 10 or selected_pairs != expected_pairs:
        raise ValueError("Expected one blur summary for every displayed method/outcome")

    records: list[dict[str, str | float | int]] = []
    for method_key, method_display in METHODS:
        for outcome in OUTCOMES:
            matches = [
                row
                for row in selected
                if row["method"] == method_key and row["outcome"] == outcome
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one row for {method_key}/{outcome}")
            row = matches[0]
            record: dict[str, str | float | int] = {
                "operator": row["operator"],
                "method": method_key,
                "method_display": method_display,
                "outcome": outcome,
                "n": int(row["n"]),
                "valid_n": int(row["valid_n"]),
                "constant_n": int(row["constant_n"]),
                "missing_reason_counts": row["missing_reason_counts"],
                "estimate": float(row["mean_targeted_advantage"]),
                "ci_low": float(row["ta_ci_low"]),
                "ci_high": float(row["ta_ci_high"]),
            }
            if not (
                float(record["ci_low"])
                <= float(record["estimate"])
                <= float(record["ci_high"])
            ):
                raise ValueError(f"Invalid interval for {method_key}/{outcome}")

            expected_n = 75 if outcome == "FP" else 78
            if record["n"] != expected_n:
                raise ValueError(f"Unexpected prespecified n for {method_key}/{outcome}")
            expected_valid = 74 if (method_key, outcome) == ("occlusion", "FP") else expected_n
            if record["valid_n"] != expected_valid:
                raise ValueError(f"Unexpected valid n for {method_key}/{outcome}")
            expected_constant = 1 if (method_key, outcome) == ("occlusion", "FP") else 0
            if record["constant_n"] != expected_constant:
                raise ValueError(f"Unexpected constant-map count for {method_key}/{outcome}")
            records.append(record)
    return records


def write_traceability_bundle(
    records: list[dict[str, str | float | int]],
) -> None:
    SOURCE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    source_path = SOURCE_DATA_DIR / "figure5_counterfactual_outcomes_source_data.csv"
    fields = [
        "figure",
        "panel",
        "operator",
        "method",
        "method_display",
        "outcome",
        "prespecified_n",
        "valid_n",
        "constant_n",
        "missing_reason_counts",
        "mean_targeted_advantage",
        "ci_low",
        "ci_high",
        "source_file",
        "row_filter",
        "display_transform",
    ]
    source_rows = []
    for record in records:
        source_rows.append(
            {
                "figure": "Figure 5",
                "panel": "single panel",
                "operator": record["operator"],
                "method": record["method"],
                "method_display": record["method_display"],
                "outcome": record["outcome"],
                "prespecified_n": record["n"],
                "valid_n": record["valid_n"],
                "constant_n": record["constant_n"],
                "missing_reason_counts": record["missing_reason_counts"],
                "mean_targeted_advantage": record["estimate"],
                "ci_low": record["ci_low"],
                "ci_high": record["ci_high"],
                "source_file": project_relative(SOURCE_FILE),
                "row_filter": (
                    f"operator=blur; method={record['method']}; outcome={record['outcome']}"
                ),
                "display_transform": (
                    "horizontal grouped bar and recorded 95% CI; no numerical transformation"
                ),
            }
        )
    with source_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(source_rows)

    mapping_path = SOURCE_DATA_DIR / "figure5_panel_source_map.csv"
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
        "figure": "Figure 5",
        "panel": "single panel - FP/FN hotspot intervention",
        "claim": (
            "Under the primary top-25% blur intervention, targeted advantage was "
            "consistently positive in FP errors but method-dependent in FN errors."
        ),
        "source_file": project_relative(SOURCE_FILE),
        "row_filter": "operator=blur; outcome in {FP,FN}; five displayed methods",
        "n": (
            "FP valid n=75 per method except Patch Occlusion n=74; FN valid n=78"
        ),
        "estimand": (
            "mean wrong-class score drop after targeted hotspot blur minus mean drop "
            "after matched random-region blur"
        ),
        "display_transform": "grouped horizontal bars with recorded 95% bootstrap CIs",
        "limitation": (
            "Conditional fixed-error model-decision effect; no retraining, deployed "
            "performance improvement, medical correctness or clinical utility."
        ),
    }
    with mapping_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=mapping_fields)
        writer.writeheader()
        writer.writerow(mapping_row)


def make_figure(
    records: list[dict[str, str | float | int]],
) -> plt.Figure:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.labelsize": 7.2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 7.0,
            "axes.linewidth": 0.7,
            "legend.fontsize": 6.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    # Fixed full-manuscript width: 180 mm x 93 mm.
    fig, ax = plt.subplots(figsize=(7.0866, 3.6614), facecolor="white")
    fig.subplots_adjust(left=0.285, right=0.96, top=0.69, bottom=0.22)

    y_centres = np.arange(len(METHODS))[::-1]
    offset = 0.17
    bar_height = 0.28

    for outcome, y_offset in (("FP", offset), ("FN", -offset)):
        outcome_records = [record for record in records if record["outcome"] == outcome]
        estimates = np.array([float(record["estimate"]) for record in outcome_records])
        ci_low = np.array([float(record["ci_low"]) for record in outcome_records])
        ci_high = np.array([float(record["ci_high"]) for record in outcome_records])
        y_positions = y_centres + y_offset
        style = OUTCOME_STYLE[outcome]

        bars = ax.barh(
            y_positions,
            estimates,
            height=bar_height,
            left=0.0,
            color=style["face"],
            edgecolor=style["edge"],
            linewidth=0.75,
            hatch=style["hatch"],
            zorder=2,
        )
        for bar in bars:
            bar.set_clip_on(True)
        ax.errorbar(
            estimates,
            y_positions,
            xerr=np.vstack((estimates - ci_low, ci_high - estimates)),
            fmt="none",
            ecolor=style["edge"],
            elinewidth=1.15,
            capsize=2.7,
            capthick=0.85,
            zorder=4,
        )

    ax.axvline(0.0, color="#555B61", linewidth=0.9, linestyle="--", zorder=1)
    ax.text(
        0.0,
        len(METHODS) - 0.26,
        "Same as random regions",
        ha="center",
        va="bottom",
        fontsize=6.1,
        color="#4B5563",
    )

    ax.set_xlim(-0.20, 0.62)
    ax.set_ylim(-0.58, len(METHODS) - 0.42)
    ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6])
    ax.set_yticks(y_centres, [display for _, display in METHODS])
    ax.set_xlabel(
        "Targeted advantage (hotspot score drop minus matched random-control drop)",
        labelpad=6,
    )
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=3, width=0.7, color="#555555")
    ax.grid(axis="x", color="#E7EAED", linewidth=0.6, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#555555")

    handles = [
        Patch(
            facecolor=OUTCOME_STYLE["FP"]["face"],
            edgecolor=OUTCOME_STYLE["FP"]["edge"],
            label="FP",
        ),
        Patch(
            facecolor=OUTCOME_STYLE["FN"]["face"],
            edgecolor=OUTCOME_STYLE["FN"]["edge"],
            hatch=OUTCOME_STYLE["FN"]["hatch"],
            label="FN",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.765),
        ncol=2,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.8,
    )

    fig.text(
        0.5,
        0.93,
        "Outcome dependence of predicted-class hotspot intervention",
        ha="center",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color="#202124",
    )
    fig.text(
        0.5,
        0.84,
        "Primary top-25% blur analysis; bars show means and whiskers show recorded 95% CIs",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#4B5563",
    )
    fig.text(
        0.96,
        0.07,
        "Valid n: FP 75 per method (Patch Occlusion 74); FN 78 per method",
        ha="right",
        va="center",
        fontsize=6.1,
        color="#4B5563",
    )
    return fig


def export_figure(fig: plt.Figure) -> None:
    base = FIGURE_DIR / "figure5_counterfactual_outcomes"
    metadata = {
        "Title": "Figure 5 - Outcome dependence of hotspot intervention",
        "Subject": "Recorded FP and FN targeted advantages under top-25% blur",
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
