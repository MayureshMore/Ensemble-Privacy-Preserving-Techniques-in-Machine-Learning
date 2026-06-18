"""Generate the paper's three figures from a list of experiment results."""
from __future__ import annotations

import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # headless / file output
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")


def fig_accuracy(results: List[Dict], path: str) -> None:
    """Fig 1 — model accuracy across privacy configurations."""
    names = [r["name"] for r in results]
    acc = [100.0 * r["final_metrics"]["accuracy"] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, acc, color=sns.color_palette("muted", len(names)))
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Model Accuracy vs. Privacy Configuration")
    ax.set_ylim(0, max(acc) * 1.15 if acc else 100)
    for bar, value in zip(bars, acc):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.5, f"{value:.1f}",
                ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_loss(results: List[Dict], path: str) -> None:
    """Fig 2 — test loss over communication rounds."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in results:
        rounds = [h["round"] for h in r["history"]]
        loss = [h["test_loss"] for h in r["history"]]
        ax.plot(rounds, loss, marker="o", markersize=3, label=r["name"])
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Test loss")
    ax.set_title("Loss over Rounds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_tradeoff(results: List[Dict], path: str) -> None:
    """Fig 3 — privacy (epsilon) vs utility (F1)."""
    finite = [r["epsilon"] for r in results
              if r["epsilon"] is not None and r["epsilon"] != float("inf")]
    placeholder = (max(finite) * 1.25) if finite else 1.0

    fig, ax = plt.subplots(figsize=(8, 5))
    for r in results:
        eps = r["epsilon"]
        x = eps if (eps is not None and eps != float("inf")) else placeholder
        y = r["final_metrics"]["f1"]
        no_dp = eps is None or eps == float("inf")
        ax.scatter(x, y, s=90, marker="^" if no_dp else "o")
        label = f"{r['name']}" + (" (no DP)" if no_dp else "")
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("Epsilon (lower = stronger privacy)")
    ax.set_ylabel("F1-Score")
    ax.set_title("Privacy vs. Utility Trade-off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_figures(results: List[Dict], out_dir: str) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = {
        "fig1_accuracy": os.path.join(out_dir, "fig1_accuracy.png"),
        "fig2_loss": os.path.join(out_dir, "fig2_loss.png"),
        "fig3_tradeoff": os.path.join(out_dir, "fig3_tradeoff.png"),
    }
    fig_accuracy(results, paths["fig1_accuracy"])
    fig_loss(results, paths["fig2_loss"])
    fig_tradeoff(results, paths["fig3_tradeoff"])
    return paths
