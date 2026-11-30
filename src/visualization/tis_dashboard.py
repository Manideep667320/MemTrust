"""
src/visualization/tis_dashboard.py
Combined TIS dashboard figure: ranking bar + heatmap + recovery scatter.
Produces the main results figure for the paper.
"""
from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from src.shared.config import OUTPUT_DIR

FIG_DIR = OUTPUT_DIR / "../results/final/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_tis_dashboard(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """
    3-panel dashboard:
      Left:   TIS ranking bar chart by failure type
      Centre: TIS heatmap (failure × importance)
      Right:  Recovery rate by failure type
    """
    if "tis_weighted" not in df.columns:
        from src.scoring.tis_scorer import compute_tis_batch
        df = compute_tis_batch(df)

    fig = plt.figure(figsize=(18, 6))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)

    # ── Panel 1: TIS ranking ─────────────────────────────────────────────────
    ax1   = fig.add_subplot(gs[0])
    order = df.groupby("failure_type")["tis_weighted"].mean().sort_values(ascending=False).index
    sns.barplot(data=df, x="tis_weighted", y="failure_type",
                order=order, palette="Reds_r", errorbar="se", ax=ax1)
    ax1.set_title("TIS Ranking", fontweight="bold")
    ax1.set_xlabel("Trust Impact Score (weighted)")
    ax1.set_ylabel("")

    # ── Panel 2: TIS heatmap ─────────────────────────────────────────────────
    ax2   = fig.add_subplot(gs[1])
    pivot = df.pivot_table(values="tis_weighted", index="failure_type",
                           columns="importance_level", aggfunc="mean"
                           ).reindex(columns=["high", "medium", "low"])
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="Reds",
                linewidths=0.5, ax=ax2, cbar_kws={"shrink": 0.8})
    ax2.set_title("TIS Heatmap\n(Failure × Importance)", fontweight="bold")
    ax2.set_xlabel("Importance Level"); ax2.set_ylabel("")

    # ── Panel 3: Recovery rate ────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[2])
    if "recovery_rate" in df.columns:
        order3 = df.groupby("failure_type")["recovery_rate"].mean().sort_values(ascending=False).index
        sns.barplot(data=df, x="recovery_rate", y="failure_type",
                    order=order3, palette="Blues_r", errorbar="se", ax=ax3)
        ax3.set_title("Recovery Rate", fontweight="bold")
        ax3.set_xlabel("Mean Recovery Rate")
        ax3.set_ylabel("")

    fig.suptitle("MemTrust — Trust Impact Analysis Dashboard",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save:
        fig.savefig(FIG_DIR / "tis_dashboard.pdf", dpi=300, bbox_inches="tight")
    return fig
