"""
CircuitDiag-Bench Chart Generator
Generates high-resolution analytical plots from real LLM evaluation results.
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY_PATH = os.path.join(ROOT_DIR, "eval", "results", "evaluation_summary.json")
CHARTS_DIR = os.path.join(ROOT_DIR, "report", "charts")


def main():
    os.makedirs(CHARTS_DIR, exist_ok=True)
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        summary = json.load(f)

    # Sort models by overall accuracy descending
    ranked = sorted(summary.values(), key=lambda x: x["accuracy"], reverse=True)
    labels = [m["display_name"] for m in ranked]
    colors = ["#1d4ed8", "#0d9488", "#7c3aed", "#d97706", "#dc2626"][: len(ranked)]

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.edgecolor"] = "#cbd5e1"
    plt.rcParams["axes.linewidth"] = 0.8

    # ---------------------------------------------------------
    # Chart 1: Overall Accuracy vs Random Baseline (25%)
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    accs = [m["accuracy"] for m in ranked]
    bars = ax.bar(labels, accs, color=colors, width=0.52, edgecolor="#0f172a", linewidth=0.7)
    ax.axhline(25.0, color="#dc2626", linestyle="--", linewidth=1.6, label="Random Chance Baseline (25.0%)")

    for bar, m in zip(bars, ranked):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 2.0,
            f"{h:.1f}%\n({m['correct_count']}/60)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#0f172a",
        )

    ax.set_ylim(0, 108)
    ax.set_ylabel("Exact-Match Diagnostic Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title("CircuitDiag-Bench: Overall Accuracy Across Evaluated LLMs (N = 60)", fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", frameon=True)
    plt.xticks(fontsize=10)
    plt.tight_layout()
    c1 = os.path.join(CHARTS_DIR, "overall_accuracy.png")
    plt.savefig(c1, dpi=300)
    plt.close()
    print(f"[OK] Saved {c1}")

    # ---------------------------------------------------------
    # Chart 2: Category-by-Category Accuracy Comparison
    # ---------------------------------------------------------
    categories = [
        "DC & Resistor Networks",
        "Semiconductors & Power",
        "Op-Amps & Filters",
        "Digital Logic & Timing",
        "Embedded Systems & Buses",
    ]
    short_cats = [
        "DC & Resistors",
        "Semiconductors\n& Power",
        "Op-Amps\n& Filters",
        "Digital Logic\n& Timing",
        "Embedded\n& Buses",
    ]

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    x = np.arange(len(categories))
    n_models = len(ranked)
    width = 0.76 / n_models

    for i, (m, col) in enumerate(zip(ranked, colors)):
        vals = [m["category_accuracy"].get(cat, 0.0) for cat in categories]
        offset = (i - (n_models - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=m["display_name"], color=col, edgecolor="#0f172a", linewidth=0.5)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.5,
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )

    ax.axhline(25.0, color="#dc2626", linestyle="--", linewidth=1.2, alpha=0.75, label="Random Baseline (25%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_cats, fontsize=10)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title("CircuitDiag-Bench: Accuracy Breakdown by Engineering Domain (12 Cases/Domain)", fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=9)
    plt.tight_layout()
    c2 = os.path.join(CHARTS_DIR, "category_breakdown.png")
    plt.savefig(c2, dpi=300)
    plt.close()
    print(f"[OK] Saved {c2}")

    # ---------------------------------------------------------
    # Chart 3: Accuracy Degradation by Difficulty Tier (Easy -> Medium -> Hard)
    # ---------------------------------------------------------
    diffs = ["Easy", "Medium", "Hard"]
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    x = np.arange(len(diffs))
    for m, col in zip(ranked, colors):
        vals = [m["difficulty_accuracy"].get(d, 0.0) for d in diffs]
        ax.plot(x, vals, marker="o", linewidth=2.6, markersize=8, label=m["display_name"], color=col)
        for xi, yi in zip(x, vals):
            ax.annotate(
                f"{yi:.0f}%",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=9,
                fontweight="bold",
                color=col,
            )

    ax.axhline(25.0, color="#dc2626", linestyle="--", linewidth=1.3, alpha=0.75, label="Random Baseline (25%)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Easy (20 cases)", "Medium (20 cases)", "Hard (20 cases)"], fontsize=10.5)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax.set_title("CircuitDiag-Bench: Diagnostic Accuracy Across Difficulty Tiers", fontsize=13, fontweight="bold", pad=12)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left", frameon=True, fontsize=9.5)
    plt.tight_layout()
    c3 = os.path.join(CHARTS_DIR, "difficulty_scaling.png")
    plt.savefig(c3, dpi=300)
    plt.close()
    print(f"[OK] Saved {c3}")

    # ---------------------------------------------------------
    # Chart 4: Positional Option Distribution (Bias Audit vs Uniform 15)
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    opts = ["A", "B", "C", "D"]
    x = np.arange(len(opts))
    width = 0.74 / n_models
    for i, (m, col) in enumerate(zip(ranked, colors)):
        counts = [m["option_distribution"].get(o, 0) for o in opts]
        offset = (i - (n_models - 1) / 2.0) * width
        ax.bar(x + offset, counts, width, label=m["display_name"], color=col, edgecolor="#0f172a", linewidth=0.5)

    ax.axhline(15.0, color="#0f172a", linestyle="--", linewidth=1.5, label="Ground Truth (15 per option)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Option A", "Option B", "Option C", "Option D"], fontsize=10.5)
    ax.set_ylim(0, 64)
    ax.set_ylabel("Number of Predictions (out of 60)", fontsize=11, fontweight="bold")
    ax.set_title("Positional Choice Bias Audit: Model Predictions vs. Balanced Ground Truth", fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    ax.legend(loc="upper center", ncol=2, frameon=True, fontsize=8.8)
    plt.tight_layout()
    c4 = os.path.join(CHARTS_DIR, "option_bias_audit.png")
    plt.savefig(c4, dpi=300)
    plt.close()
    print(f"[OK] Saved {c4}")


if __name__ == "__main__":
    main()
