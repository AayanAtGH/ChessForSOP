"""
generate_arch_plot.py - Generate a squarish-rectangular architecture pipeline PNG for Slide 8.
"""

import shutil
import sys
from pathlib import Path

SCRATCH_LIBS = r"C:\Users\Asus\.gemini\antigravity\brain\4c1ddc07-eeaf-452c-9f4f-5930e165abd5\scratch\pylibs"
if Path(SCRATCH_LIBS).exists():
    sys.path.insert(0, SCRATCH_LIBS)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR / "plots"
ARTIFACT_DIR = Path(r"C:\Users\Asus\.gemini\antigravity\brain\4c1ddc07-eeaf-452c-9f4f-5930e165abd5")

BG_COLOR = "#121316"
PANEL_COLOR = "#1A1C20"
TEXT_COLOR = "#ECEFF4"
SUBTEXT_COLOR = "#A0AAB8"
COLOR_NNUE_FC2 = "#5E81AC"
COLOR_NNUE_FC1 = "#88C0D0"
COLOR_POLICY = "#A3BE8C"
COLOR_ACCENT = "#EBCB8B"


def make_plot4_architecture_diagram():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": BG_COLOR,
        "text.color": TEXT_COLOR,
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    })

    fig, ax = plt.subplots(figsize=(8.4, 6.2), dpi=240)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.5)
    ax.axis("off")

    ax.text(
        5.0, 7.05,
        "Phase 2: Supervised ResNet Policy Network Pipeline",
        ha="center", va="center", fontsize=15, fontweight="bold", color=TEXT_COLOR
    )

    # 2-row snake layout (Row 1: left to right, Row 2: right to left)
    boxes = [
        # Row 1 (top)
        (0.45, 4.25, 2.65, 1.9, "1. Board State (FEN)", "Raw Chess Position\nKasparov to Move", COLOR_NNUE_FC2),
        (3.68, 4.25, 2.65, 1.9, "2. Spatial Tensor", "18 x 8 x 8 Planes\n• 12 Piece Planes\n• Turn, Castling, EP", COLOR_NNUE_FC1),
        (6.90, 4.25, 2.65, 1.9, "3. Input Stem", "3x3 Conv (18 -> 128)\n+ BatchNorm2d\n+ ReLU Activation", COLOR_NNUE_FC1),
        # Row 2 (bottom, right to left)
        (6.90, 1.05, 2.65, 1.9, "4. Residual Tower", "6 x Residual Blocks\n128 Channels (3x3 Conv)\n+ Skip Connections", COLOR_POLICY),
        (3.68, 1.05, 2.65, 1.9, "5. Policy Head", "1x1 Conv (128 -> 32)\nFlatten (2048-d)\nLinear (2048 -> 4228)", COLOR_POLICY),
        (0.45, 1.05, 2.65, 1.9, "6. Legal Mask & Output", "Illegal Logits -> -inf\nSoftmax over Legal Moves\nP(move | position)", COLOR_ACCENT),
    ]

    for (x, y, w, h, title, desc, border_col) in boxes:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.18",
            facecolor=PANEL_COLOR,
            edgecolor=border_col,
            linewidth=2.4,
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2, y + h - 0.38,
            title,
            ha="center", va="center",
            fontsize=11, fontweight="bold", color=border_col, zorder=3
        )
        ax.text(
            x + w / 2, y + (h - 0.45) / 2,
            desc,
            ha="center", va="center",
            fontsize=9.6, color=TEXT_COLOR, linespacing=1.35, zorder=3
        )

    arrow_kw = dict(arrowstyle="-|>", mutation_scale=22, color=TEXT_COLOR, lw=2.4, zorder=4)

    # Row 1 arrows: 1 -> 2, 2 -> 3
    ax.add_patch(FancyArrowPatch((3.18, 5.2), (3.60, 5.2), **arrow_kw))
    ax.add_patch(FancyArrowPatch((6.41, 5.2), (6.82, 5.2), **arrow_kw))

    # Downward arrow: 3 -> 4
    ax.add_patch(FancyArrowPatch((8.22, 4.15), (8.22, 3.05), **arrow_kw))

    # Row 2 arrows: 4 -> 5, 5 -> 6 (right to left)
    ax.add_patch(FancyArrowPatch((6.82, 2.0), (6.41, 2.0), **arrow_kw))
    ax.add_patch(FancyArrowPatch((3.60, 2.0), (3.18, 2.0), **arrow_kw))

    # Footer summary pill
    ax.text(
        5.0, 0.32,
        "Total Parameters: 10.46M   |   Vocabulary: 4,228 Moves   |   Loss: Cross-Entropy",
        ha="center", va="center", fontsize=10.5, fontweight="bold", color=SUBTEXT_COLOR
    )

    fig.tight_layout()
    out_path = PLOTS_DIR / "plot4_policy_architecture.png"
    fig.savefig(out_path, dpi=240)
    plt.close(fig)

    print(f"Generated: {out_path}")
    if ARTIFACT_DIR.exists():
        dest = ARTIFACT_DIR / out_path.name
        shutil.copy2(out_path, dest)
        print(f"Copied to artifact dir: {dest}")


if __name__ == "__main__":
    make_plot4_architecture_diagram()
