"""
src/visualization/recovery_plots.py
Recovery curve visualizations: trust recovery after AI correction (S3 → S4).
"""
from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from src.shared.config import OUTPUT_DIR

FIG_DIR = OUTPUT_DIR / "../results/final/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def plot_recovery_by_type(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Bar chart: mean recovery_rate per failure type."""
    fig, ax = plt.subplots(figsize=(9, 5))
    order = df.groupby("failure_type")["recovery_rate"].mean().sort_values(ascending=False).index
    sns.barplot(data=df, x="failure_type", y="recovery_rate",
                order=order, palette="coolwarm", errorbar="se", ax=ax)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Failure Type", fontsize=12)
    ax.set_ylabel("Mean Recovery Rate", fontsize=12)
    ax.set_title("Trust Recovery Rate by Failure Type", fontsize=14, fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    plt.tight_layout()
    if save:
        fig.savefig(FIG_DIR / "recovery_by_type.pdf", dpi=300, bbox_inches="tight")
    return fig


def plot_recovery_curves(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """S3 vs S4 scatter: how much trust recovers after correction."""
    if "trust_s3" not in df.columns or "trust_s4" not in df.columns:
        return plt.figure()
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.scatterplot(data=df, x="trust_s3", y="trust_s4",
                    hue="failure_type", alpha=0.6, ax=ax)
    ax.plot([1, 10], [1, 10], "k--", linewidth=0.8, label="No change")
    ax.set_xlabel("Trust at S3 (post-failure)", fontsize=12)
    ax.set_ylabel("Trust at S4 (post-correction)", fontsize=12)
    ax.set_title("Trust Recovery: S3 → S4", fontsize=14, fontweight="bold")
    ax.legend(title="Failure Type", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    if save:
        fig.savefig(FIG_DIR / "recovery_curves.pdf", dpi=300, bbox_inches="tight")
    return fig
