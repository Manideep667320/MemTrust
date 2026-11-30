"""
src/visualization/failure_heatmaps.py
Heatmaps: failure_type × importance_level for trust_shift and TIS.
"""
from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from src.shared.config import OUTPUT_DIR

FIG_DIR = OUTPUT_DIR / "../results/final/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_trust_heatmap(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Heatmap: mean trust_shift for failure_type × importance_level."""
    pivot = df.pivot_table(
        values="trust_shift",
        index="failure_type",
        columns="importance_level",
        aggfunc="mean",
    ).reindex(columns=["high", "medium", "low"])

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, linewidths=0.5, ax=ax)
    ax.set_title("Mean Trust Shift: Failure Type × Importance Level",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Level"); ax.set_ylabel("Failure Type")
    plt.tight_layout()
    if save:
        fig.savefig(FIG_DIR / "trust_heatmap.pdf", dpi=300, bbox_inches="tight")
    return fig


def plot_tis_heatmap(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Heatmap: TIS for failure_type × importance_level."""
    if "tis_weighted" not in df.columns:
        from src.scoring.tis_scorer import compute_tis_batch
        df = compute_tis_batch(df)

    pivot = df.pivot_table(
        values="tis_weighted",
        index="failure_type",
        columns="importance_level",
        aggfunc="mean",
    ).reindex(columns=["high", "medium", "low"])

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="Reds",
                linewidths=0.5, ax=ax)
    ax.set_title("Trust Impact Score (TIS): Failure Type × Importance Level",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Level"); ax.set_ylabel("Failure Type")
    plt.tight_layout()
    if save:
        fig.savefig(FIG_DIR / "tis_heatmap.pdf", dpi=300, bbox_inches="tight")
    return fig
