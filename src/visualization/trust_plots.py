"""
src/visualization/trust_plots.py
Trust shift visualizations: bar charts, box plots, line plots across sessions.
"""
from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from src.shared.config import OUTPUT_DIR

FIG_DIR = OUTPUT_DIR / "../results/final/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PALETTE = {
    "fabricated_fact":    "#c0392b",
    "stale_memory":       "#e67e22",
    "misattribution":     "#8e44ad",
    "conflicting_memory": "#2980b9",
    "over_generalisation":"#27ae60",
}


def plot_trust_shift_by_type(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Bar chart: mean trust shift per failure type."""
    fig, ax = plt.subplots(figsize=(9, 5))
    order = df.groupby("failure_type")["trust_shift"].mean().sort_values().index
    sns.barplot(data=df, x="failure_type", y="trust_shift",
                order=order, palette=PALETTE, errorbar="se", ax=ax)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Failure Type", fontsize=12)
    ax.set_ylabel("Mean Trust Shift (ΔTrust)", fontsize=12)
    ax.set_title("Trust Shift by Memory Failure Type", fontsize=14, fontweight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")
    plt.tight_layout()
    if save:
        fig.savefig(FIG_DIR / "trust_shift_by_type.pdf", dpi=300, bbox_inches="tight")
    return fig


def plot_trust_shift_by_importance(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Bar chart: mean trust shift per importance level."""
    fig, ax = plt.subplots(figsize=(6, 4))
    order = ["high", "medium", "low"]
    sns.barplot(data=df, x="importance_level", y="trust_shift",
                order=order, palette="Blues_r", errorbar="se", ax=ax)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Importance Level", fontsize=12)
    ax.set_ylabel("Mean Trust Shift", fontsize=12)
    ax.set_title("Trust Shift by Memory Importance Level", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save:
        fig.savefig(FIG_DIR / "trust_shift_by_importance.pdf", dpi=300, bbox_inches="tight")
    return fig


def plot_trust_across_sessions(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Line plot: mean trust rating S1 → S2 → S3 → S4 per failure type."""
    session_cols = [c for c in ["trust_s1", "trust_s2", "trust_s3", "trust_s4"] if c in df.columns]
    if not session_cols:
        return plt.figure()

    melted = df.melt(id_vars=["failure_type"], value_vars=session_cols,
                     var_name="session", value_name="trust_rating")
    melted["session"] = melted["session"].str.upper().str.replace("_", " ")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.lineplot(data=melted, x="session", y="trust_rating",
                 hue="failure_type", palette=PALETTE, marker="o", ax=ax)
    ax.set_xlabel("Session", fontsize=12)
    ax.set_ylabel("Mean Trust Rating (1–10)", fontsize=12)
    ax.set_title("Trust Trajectory Across Sessions", fontsize=14, fontweight="bold")
    ax.legend(title="Failure Type", bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
    if save:
        fig.savefig(FIG_DIR / "trust_across_sessions.pdf", dpi=300, bbox_inches="tight")
    return fig
