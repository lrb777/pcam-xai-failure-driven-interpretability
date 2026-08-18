from pathlib import Path
import csv
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


FIGURES = Path(__file__).resolve().parents[1]
SOURCE = FIGURES / "source_data"
RESNET_CSV = SOURCE / "figure_training_checkpoint_resnet.csv"
VIT_CSV = SOURCE / "figure_training_checkpoint_vit.csv"
STEM = FIGURES / "figure_training_checkpoint"

COLORS = {
    "ink": "#2D2F33",
    "muted": "#66717E",
    "line": "#9AA3AA",
    "grid": "#E2E5E8",
    "resnet": "#3B6FB6",
    "resnet_fill": "#EAF1FA",
    "vit": "#D98536",
    "vit_fill": "#FFF3E7",
    "purple": "#7252A3",
    "purple_fill": "#FAF8FC",
    "neutral": "#F4F5F6",
}


def load_history(path, expected_epochs):
    required = {"epoch", "train_loss", "val_loss", "auc"}
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = required - fields
        if missing:
            raise ValueError(f"Missing columns in {path.name}: {sorted(missing)}")
        for raw in reader:
            row = {
                "epoch": int(raw["epoch"]),
                "train_loss": float(raw["train_loss"]),
                "val_loss": float(raw["val_loss"]),
                "auc": float(raw["auc"]),
            }
            if not all(math.isfinite(value) for value in row.values()):
                raise ValueError(f"Non-finite value in {path.name}, epoch {row['epoch']}")
            rows.append(row)

    epochs = [row["epoch"] for row in rows]
    if epochs != list(range(1, expected_epochs + 1)):
        raise ValueError(f"Unexpected epoch sequence in {path.name}: {epochs}")
    return rows


def rounded_box(fig, x, y, w, h, edge, face, linewidth=0.9, linestyle="-", radius=0.010):
    fig.patches.append(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.006,rounding_size={radius}",
            linewidth=linewidth, edgecolor=edge, facecolor=face,
            linestyle=linestyle, transform=fig.transFigure, zorder=-2,
        )
    )


def style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLORS["line"])
    ax.spines["bottom"].set_color(COLORS["line"])
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)
    ax.tick_params(axis="both", colors=COLORS["muted"], labelsize=5.2, length=2.2, width=0.6)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def build_figure(resnet, vit):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 6.2,
        "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(7.0866, 4.0551), facecolor="white")
    fig.text(0.5, 0.955, "Recorded training histories make checkpoint selection auditable", ha="center", va="center", fontsize=10.0, fontweight="bold", color=COLORS["ink"])
    fig.text(0.5, 0.918, "All stored epochs are shown directly; checkpoint selection used validation ROC AUC rather than the holdout", ha="center", va="center", fontsize=6.3, color=COLORS["muted"])

    rounded_box(fig, 0.045, 0.50, 0.91, 0.335, COLORS["purple"], COLORS["purple_fill"])
    rounded_box(fig, 0.055, 0.19, 0.42, 0.245, COLORS["resnet"], COLORS["resnet_fill"])
    rounded_box(fig, 0.525, 0.19, 0.42, 0.245, COLORS["vit"], COLORS["vit_fill"])
    rounded_box(fig, 0.11, 0.055, 0.78, 0.075, COLORS["line"], COLORS["neutral"], linewidth=0.8, linestyle="--", radius=0.008)

    fig.text(0.065, 0.805, "a", fontsize=8.8, fontweight="bold", color=COLORS["ink"])
    fig.text(0.095, 0.805, "Validation ROC AUC by epoch", fontsize=6.8, fontweight="bold", color=COLORS["ink"])
    fig.text(0.075, 0.405, "b", fontsize=8.8, fontweight="bold", color=COLORS["ink"])
    fig.text(0.105, 0.405, "ResNet-50 loss history", fontsize=6.6, fontweight="bold", color=COLORS["ink"])
    fig.text(0.445, 0.405, "10 epochs", ha="right", fontsize=5.0, color=COLORS["muted"])
    fig.text(0.545, 0.405, "c", fontsize=8.8, fontweight="bold", color=COLORS["ink"])
    fig.text(0.575, 0.405, "ViT-B/16 loss history", fontsize=6.6, fontweight="bold", color=COLORS["ink"])
    fig.text(0.915, 0.405, "16 epochs", ha="right", fontsize=5.0, color=COLORS["muted"])

    # Panel a: all recorded validation ROC AUC values.
    ax_auc = fig.add_axes([0.09, 0.565, 0.59, 0.19])
    style_axis(ax_auc)
    r_epoch = [row["epoch"] for row in resnet]
    r_auc = [row["auc"] for row in resnet]
    v_epoch = [row["epoch"] for row in vit]
    v_auc = [row["auc"] for row in vit]
    ax_auc.plot(r_epoch, r_auc, color=COLORS["resnet"], linewidth=1.25, marker="o", markersize=2.5, label="ResNet-50", zorder=3)
    ax_auc.plot(v_epoch, v_auc, color=COLORS["vit"], linewidth=1.25, marker="s", markersize=2.4, label="ViT-B/16", zorder=3)
    ax_auc.set_xlim(0.5, 17.5)
    ax_auc.set_ylim(0.925, 0.990)
    ax_auc.set_xticks([1, 4, 8, 12, 16])
    ax_auc.set_yticks([0.93, 0.95, 0.97, 0.99])
    ax_auc.set_xlabel("Epoch", fontsize=5.4, color=COLORS["muted"], labelpad=2)
    ax_auc.set_ylabel("Validation ROC AUC", fontsize=5.4, color=COLORS["muted"], labelpad=3)

    r_selected = next(row for row in resnet if row["epoch"] == 6)
    v_selected = next(row for row in vit if row["epoch"] == 11)
    ax_auc.axvline(6, color=COLORS["resnet"], linewidth=0.8, linestyle="--", zorder=1)
    ax_auc.axvline(11, color=COLORS["vit"], linewidth=0.8, linestyle="--", zorder=1)
    ax_auc.plot([6], [r_selected["auc"]], marker="o", markersize=5.2, markerfacecolor="white", markeredgecolor=COLORS["resnet"], markeredgewidth=1.1, zorder=5)
    ax_auc.plot([11], [v_selected["auc"]], marker="s", markersize=5.0, markerfacecolor="white", markeredgecolor=COLORS["vit"], markeredgewidth=1.1, zorder=5)
    ax_auc.annotate("ResNet checkpoint\nepoch 6", xy=(6, r_selected["auc"]), xytext=(5.5, 0.987), ha="right", va="top", fontsize=5.0, color=COLORS["resnet"], arrowprops={"arrowstyle": "-", "color": COLORS["resnet"], "lw": 0.65})
    ax_auc.annotate("ViT checkpoint\nepoch 11", xy=(11, v_selected["auc"]), xytext=(12.0, 0.937), ha="left", va="bottom", fontsize=5.0, color=COLORS["vit"], arrowprops={"arrowstyle": "-", "color": COLORS["vit"], "lw": 0.65})
    ax_auc.text(10.25, r_auc[-1] + 0.0014, "ResNet-50", fontsize=5.0, fontweight="bold", color=COLORS["resnet"], va="center")
    ax_auc.text(16.2, v_auc[-1], "ViT-B/16", fontsize=5.0, fontweight="bold", color=COLORS["vit"], va="center")

    rounded_box(fig, 0.72, 0.555, 0.20, 0.18, COLORS["line"], "white", linewidth=0.8, linestyle="--", radius=0.007)
    fig.text(0.82, 0.705, "Checkpoint rule", ha="center", fontsize=5.7, fontweight="bold", color=COLORS["purple"])
    fig.text(0.82, 0.67, "Monitor validation ROC AUC", ha="center", fontsize=5.1, color=COLORS["ink"])
    fig.text(0.82, 0.635, "Patience = 5", ha="center", fontsize=5.0, color=COLORS["muted"])
    fig.text(0.82, 0.607, "Minimum change = 0.001", ha="center", fontsize=5.0, color=COLORS["muted"])
    fig.text(0.82, 0.575, "Holdout not used", ha="center", fontsize=5.1, fontweight="bold", color=COLORS["muted"])

    # Panels b and c: complete loss histories on a shared y-scale.
    ax_r = fig.add_axes([0.105, 0.25, 0.31, 0.115])
    ax_v = fig.add_axes([0.575, 0.25, 0.31, 0.115])
    for axis in (ax_r, ax_v):
        style_axis(axis)
        axis.set_ylim(0.015, 0.062)
        axis.set_yticks([0.02, 0.04, 0.06])
        axis.set_xlabel("Epoch", fontsize=5.2, color=COLORS["muted"], labelpad=1)
        axis.set_ylabel("Loss", fontsize=5.2, color=COLORS["muted"], labelpad=2)

    ax_r.plot(r_epoch, [row["train_loss"] for row in resnet], color=COLORS["resnet"], linewidth=1.15, label="Training")
    ax_r.plot(r_epoch, [row["val_loss"] for row in resnet], color=COLORS["resnet"], linewidth=1.05, linestyle="--", label="Validation")
    ax_r.axvline(6, color=COLORS["resnet"], linewidth=0.7, linestyle=":")
    ax_r.set_xlim(0.5, 10.5)
    ax_r.set_xticks([1, 5, 10])
    ax_r.legend(loc="upper right", fontsize=5.0, frameon=False, handlelength=1.7, borderpad=0.1, labelspacing=0.25)

    ax_v.plot(v_epoch, [row["train_loss"] for row in vit], color=COLORS["vit"], linewidth=1.15, label="Training")
    ax_v.plot(v_epoch, [row["val_loss"] for row in vit], color=COLORS["vit"], linewidth=1.05, linestyle="--", label="Validation")
    ax_v.axvline(11, color=COLORS["vit"], linewidth=0.7, linestyle=":")
    ax_v.set_xlim(0.5, 16.5)
    ax_v.set_xticks([1, 5, 10, 15])
    ax_v.legend(loc="upper right", fontsize=5.0, frameon=False, handlelength=1.7, borderpad=0.1, labelspacing=0.25)

    fig.text(0.5, 0.101, "One recorded training run per model; no uncertainty interval or between-run test is available", ha="center", fontsize=5.7, fontweight="bold", color=COLORS["ink"])
    fig.text(0.5, 0.075, "The histories document optimisation and checkpoint selection; they do not establish generalisation or a ViT training failure", ha="center", fontsize=5.0, color=COLORS["muted"])
    return fig


def main():
    resnet = load_history(RESNET_CSV, expected_epochs=10)
    vit = load_history(VIT_CSV, expected_epochs=16)
    fig = build_figure(resnet, vit)
    metadata = {
        "Title": "Recorded training histories make checkpoint selection auditable",
        "Subject": "Complete stored validation ROC AUC and loss histories for the final model runs",
    }
    fig.savefig(f"{STEM}.svg", facecolor="white")
    fig.savefig(f"{STEM}.pdf", facecolor="white", metadata=metadata)
    fig.savefig(f"{STEM}.png", dpi=300, facecolor="white")
    fig.savefig(f"{STEM}.tiff", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    main()
