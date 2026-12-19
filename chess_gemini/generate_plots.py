"""
generate_plots.py - Generate publication/presentation-ready charts for the Mid-Semester Presentation.

Saves high-DPI PNG charts to chess_gemini/plots/ and copies them to the artifact directory.
"""

import json
import shutil
import sys
from pathlib import Path

# Add scratch pylibs if matplotlib is installed there
SCRATCH_LIBS = r"C:\Users\Asus\.gemini\antigravity\brain\4c1ddc07-eeaf-452c-9f4f-5930e165abd5\scratch\pylibs"
if Path(SCRATCH_LIBS).exists():
    sys.path.insert(0, SCRATCH_LIBS)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PLOTS_DIR = BASE_DIR / "plots"
ARTIFACT_DIR = Path(r"C:\Users\Asus\.gemini\antigravity\brain\4c1ddc07-eeaf-452c-9f4f-5930e165abd5")

# Presentation dark palette matching user's existing slide screenshots
BG_COLOR = "#121316"
PANEL_COLOR = "#1A1C20"
TEXT_COLOR = "#ECEFF4"
SUBTEXT_COLOR = "#A0AAB8"
GRID_COLOR = "#2A2E37"
COLOR_NNUE_FC2 = "#5E81AC"
COLOR_NNUE_FC1 = "#88C0D0"
COLOR_POLICY = "#A3BE8C"
COLOR_ACCENT = "#EBCB8B"
COLOR_HIGHLIGHT = "#BF616A"


def setup_dark_style():
    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": PANEL_COLOR,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "grid.color": GRID_COLOR,
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 11,
    })


def make_plot1_metrics_comparison():
    """Plot 1: Hit@k and MRR comparison between NNUE Retrieval and ResNet Policy Net."""
    labels = ["Hit@1", "Hit@5", "Hit@10", "Hit@20", "MRR (×100)"]
    fc2_vals = [16.89, 24.49, 28.92, 34.20, 20.63]
    fc1_vals = [18.15, 26.81, 31.56, 37.57, 22.40]
    policy_vals = [29.76, 56.89, 70.08, 85.96, 43.07]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10.5, 5.5), dpi=220)
    rects1 = ax.bar(x - width, fc2_vals, width, label="Phase 1: NNUE fc2 (Retrieval)", color=COLOR_NNUE_FC2, edgecolor="none", zorder=3)
    rects2 = ax.bar(x, fc1_vals, width, label="Phase 1: NNUE fc1 (Best Retrieval)", color=COLOR_NNUE_FC1, edgecolor="none", zorder=3)
    rects3 = ax.bar(x + width, policy_vals, width, label="Phase 2: ResNet Policy Net (Ours)", color=COLOR_POLICY, edgecolor="none", zorder=3)

    ax.set_ylabel("Score / Accuracy (%)", fontsize=12, fontweight="bold")
    ax.set_title("Move Prediction Performance on 1,895 Held-Out Kasparov Positions", fontsize=14, fontweight="bold", pad=16)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12, fontweight="bold")
    ax.set_ylim(0, 98)
    ax.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
    ax.legend(frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=11, loc="upper left")

    for rects, is_bold in [(rects1, False), (rects2, False), (rects3, True)]:
        for rect in rects:
            h = rect.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.5 if not is_bold else 10.5,
                fontweight="bold" if is_bold else "normal",
                color=COLOR_POLICY if is_bold else SUBTEXT_COLOR,
            )

    fig.tight_layout()
    out_path = PLOTS_DIR / "plot1_hit_at_k_comparison.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def make_plot2_stratified_diagnostic():
    """Plot 2: Stratified generalization diagnostic (FEN-matched vs Novel FEN-unmatched)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=220)

    # Panel A: Accuracy on Seen vs Novel Positions
    categories = ["FEN-Matched\n(371 Seen Openings)", "FEN-Unmatched\n(1,524 Novel Positions)"]
    nnue_acc = [75.20, 1.64]
    policy_acc = [74.12, 18.96]

    x = np.arange(len(categories))
    width = 0.32
    b1 = ax1.bar(x - width / 2, nnue_acc, width, label="Phase 1: NNUE fc1", color=COLOR_NNUE_FC1, zorder=3)
    b2 = ax1.bar(x + width / 2, policy_acc, width, label="Phase 2: ResNet Policy Net", color=COLOR_POLICY, zorder=3)

    ax1.set_ylabel("Top-1 Accuracy (%)", fontsize=11, fontweight="bold")
    ax1.set_title("A. Top-1 Accuracy: Seen Openings vs. Novel Positions", fontsize=12.5, fontweight="bold", pad=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(categories, fontsize=11, fontweight="bold")
    ax1.set_ylim(0, 88)
    ax1.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
    ax1.legend(frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=10)

    for bars, col in [(b1, SUBTEXT_COLOR), (b2, COLOR_POLICY)]:
        for rect in bars:
            h = rect.get_height()
            ax1.annotate(
                f"{h:.1f}%",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10.5,
                fontweight="bold",
                color=col,
            )

    # Panel B: Breakdown of "Model-Only" Stylistic Hits (Missed by Stockfish d=10)
    models = ["NNUE fc2\n(Retrieval)", "NNUE fc1\n(Best Retrieval)", "ResNet Policy Net\n(Ours - Phase 2)"]
    from_fen = np.array([118, 111, 129])
    from_novel = np.array([19, 25, 95])

    x2 = np.arange(len(models))
    w2 = 0.45
    p1 = ax2.bar(x2, from_fen, w2, label="From Exact FEN Lookup (Memorized)", color=COLOR_NNUE_FC2, zorder=3)
    p2 = ax2.bar(x2, from_novel, w2, bottom=from_fen, label="From Novel Positions (Genuine Style Signal)", color=COLOR_ACCENT, zorder=3)

    ax2.set_ylabel("Number of Stylistic Hits (Missed by Stockfish)", fontsize=11, fontweight="bold")
    ax2.set_title("B. Source of 'Model-Only' Stylistic Hits", fontsize=12.5, fontweight="bold", pad=12)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(models, fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, 260)
    ax2.grid(axis="y", linestyle="--", alpha=0.6, zorder=0)
    ax2.legend(frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=9.5, loc="upper left")

    for i in range(len(models)):
        tot = from_fen[i] + from_novel[i]
        ax2.annotate(
            f"Novel: {from_novel[i]}\n(Total: {tot})",
            xy=(x2[i], tot),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=COLOR_ACCENT if i == 2 else TEXT_COLOR,
        )

    fig.tight_layout()
    out_path = PLOTS_DIR / "plot2_stratified_generalization.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def make_plot3_training_curves():
    """Plot 3: 15-Epoch Training & Validation Progression."""
    history_path = BASE_DIR / "training_history.json"
    with open(history_path, "r") as f:
        history = json.load(f)

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    hit1 = [h["legal_hit@1"] * 100 for h in history]
    hit5 = [h["legal_hit@5"] * 100 for h in history]
    mrr = [h["mrr"] * 100 for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=220)

    # Panel A: Validation Metrics Progression
    ax1.plot(epochs, hit5, marker="o", linewidth=2.4, color=COLOR_ACCENT, label="Validation Legal Hit@5 (%)")
    ax1.plot(epochs, mrr, marker="s", linewidth=2.2, color=COLOR_NNUE_FC1, label="Validation MRR (×100)")
    ax1.plot(epochs, hit1, marker="^", linewidth=2.6, color=COLOR_POLICY, label="Validation Legal Hit@1 (%)")
    ax1.axhline(18.15, color=COLOR_HIGHLIGHT, linestyle="--", linewidth=1.6, label="Phase 1 NNUE Best Hit@1 (18.15%)")

    ax1.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Validation Metric (%)", fontsize=11, fontweight="bold")
    ax1.set_title("A. Held-Out Validation Accuracy Across 15 Epochs", fontsize=12.5, fontweight="bold", pad=12)
    ax1.set_xticks(epochs)
    ax1.set_ylim(14, 72)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=8.8, loc="upper left", ncol=2)

    # Panel B: Training Cross-Entropy Loss
    ax2.plot(epochs, train_loss, marker="o", linewidth=2.5, color=COLOR_HIGHLIGHT, label="Training Cross-Entropy Loss")
    ax2.set_xlabel("Epoch", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Cross-Entropy Loss", fontsize=11, fontweight="bold")
    ax2.set_title("B. Supervised Policy Training Loss Convergence", fontsize=12.5, fontweight="bold", pad=12)
    ax2.set_xticks(epochs)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(frameon=True, facecolor=BG_COLOR, edgecolor=GRID_COLOR, fontsize=10, loc="upper right")

    fig.tight_layout()
    out_path = PLOTS_DIR / "plot3_training_curves.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    setup_dark_style()

    paths = [
        make_plot1_metrics_comparison(),
        make_plot2_stratified_diagnostic(),
        make_plot3_training_curves(),
    ]

    for p in paths:
        print(f"Generated: {p}")
        if ARTIFACT_DIR.exists():
            dest = ARTIFACT_DIR / p.name
            shutil.copy2(p, dest)
            print(f"Copied to artifact dir: {dest}")


if __name__ == "__main__":
    main()
