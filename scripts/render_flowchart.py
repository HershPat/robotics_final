"""Render the editable flowchart source as a submission PDF and SVG."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission_package" / "documents"


def box(ax, x, y, w, h, title, body, color):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.2, edgecolor="#243447", facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
            fontsize=9, fontweight="bold", color="#17202a")
    ax.text(x + w / 2, y + h * 0.32, body, ha="center", va="center",
            fontsize=7.2, color="#17202a", linespacing=1.15)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=12, linewidth=1.1,
                                 color="#34495e"))


def render():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_title("Learning Where to Grasp: One-Shot Visual Correspondence",
                 fontsize=18, fontweight="bold", pad=16)
    ax.text(8, 8.58, "Inputs → three prediction methods → evaluation and saved outputs",
            ha="center", fontsize=10, color="#52616b")

    box(ax, .35, 7.35, 2.15, .72, "Inputs",
        "reference image + point\ntarget image + box", "#d6eaf8")
    box(ax, 3.0, 7.35, 2.25, .72, "Dataset record",
        "RGB paths, grasp mean\nmask and bounding box", "#d6eaf8")
    box(ax, 5.8, 7.35, 2.25, .72, "Preprocess",
        "resize + normalize\ncoordinate scales", "#d6eaf8")
    arrow(ax, 2.5, 7.71, 3.0, 7.71); arrow(ax, 5.25, 7.71, 5.8, 7.71)

    box(ax, .35, 5.45, 2.25, .78, "SIFT baseline",
        "grayscale + descriptors\nreference and target", "#fce4d6")
    box(ax, 3.05, 5.45, 2.25, .78, "Ratio + RANSAC",
        "filter matches\nhomography", "#fce4d6")
    box(ax, 5.75, 5.45, 2.25, .78, "SIFT point",
        "transform reference point\nreject invalid result", "#fce4d6")
    arrow(ax, 2.6, 5.84, 3.05, 5.84); arrow(ax, 5.3, 5.84, 5.75, 5.84)

    box(ax, .35, 3.25, 2.25, .82, "DINOv2 features",
        "dense normalized\npatch feature grids", "#e8daef")
    box(ax, 3.05, 3.25, 2.25, .82, "Reference vector",
        "point → patch\noptional neighbors", "#e8daef")
    box(ax, 5.75, 3.25, 2.25, .82, "DINO point",
        "cosine similarity\nbest target patch", "#e8daef")
    arrow(ax, 2.6, 3.66, 3.05, 3.66); arrow(ax, 5.3, 3.66, 5.75, 3.66)

    box(ax, 8.65, 5.45, 2.25, .78, "SAM mask",
        "target box prompt\nbest binary mask", "#d5f5e3")
    box(ax, 11.35, 5.45, 2.25, .78, "Mask to grid",
        "resize mask\ncoverage > 0.3", "#d5f5e3")
    box(ax, 14.05, 5.45, 1.55, .78, "DINO+SAM",
        "exclude\nbackground", "#d5f5e3")
    arrow(ax, 10.9, 5.84, 11.35, 5.84); arrow(ax, 13.6, 5.84, 14.05, 5.84)
    arrow(ax, 7.0, 7.35, 9.4, 6.23); arrow(ax, 7.0, 3.25, 9.4, 5.45)

    box(ax, 8.65, 3.25, 2.25, .82, "Predicted point",
        "SIFT, DINOv2, or\nDINOv2+SAM", "#fff2cc")
    box(ax, 11.35, 3.25, 2.25, .82, "Evaluation",
        "normalized error\nPCK at alpha 0.1", "#fff2cc")
    box(ax, 14.05, 3.25, 1.55, .82, "Outputs",
        "CSV, plots,\ndemo", "#fff2cc")
    arrow(ax, 7.0, 5.84, 8.65, 3.95); arrow(ax, 7.0, 3.66, 8.65, 3.66)
    arrow(ax, 14.85, 5.45, 9.8, 4.07); arrow(ax, 10.9, 3.66, 11.35, 3.66)
    arrow(ax, 13.6, 3.66, 14.05, 3.66)

    ax.text(8, 1.92, "Development split: 48 pairs tune settings | Test split: 42 pairs report final results",
            ha="center", fontsize=9.5, color="#34495e")
    ax.text(8, 1.48, "Reference and target are different physical objects within the same category; object identities are shared across splits.",
            ha="center", fontsize=8.2, color="#52616b")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "FLOWCHART.pdf", bbox_inches="tight")
    fig.savefig(OUT / "FLOWCHART.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    render()
