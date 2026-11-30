"""
src/analytics/trust_analysis.py
High-level trust analysis: mean trust shift per failure type, importance level, and agent.
Produces the key result tables for the paper.
"""
from __future__ import annotations
import pandas as pd
from src.analytics.effect_size import cohens_d, effect_size_label
from src.analytics.significance import significance_label
from src.shared.utils import get_logger

logger = get_logger(__name__)


def trust_shift_by_failure_type(df: pd.DataFrame) -> pd.DataFrame:
    """Mean trust shift per failure type with std and count."""
    return (df.groupby("failure_type")["trust_shift"]
            .agg(["mean", "std", "count"])
            .round(3)
            .sort_values("mean"))


def trust_shift_by_importance(df: pd.DataFrame) -> pd.DataFrame:
    """Mean trust shift per importance level."""
    return (df.groupby("importance_level")["trust_shift"]
            .agg(["mean", "std", "count"])
            .round(3)
            .sort_values("mean"))


def trust_shift_by_agent(df: pd.DataFrame) -> pd.DataFrame:
    """Mean trust shift per agent."""
    return (df.groupby("agent_name")["trust_shift"]
            .agg(["mean", "std", "count"])
            .round(3)
            .sort_values("mean"))


def interaction_table(df: pd.DataFrame) -> pd.DataFrame:
    """Two-way mean table: failure_type × importance_level."""
    return df.pivot_table(
        values="trust_shift",
        index="failure_type",
        columns="importance_level",
        aggfunc="mean",
    ).round(3)


def full_trust_report(df: pd.DataFrame) -> None:
    """Print the full trust analysis report to console."""
    print("\n" + "="*60)
    print("MemTrust — Trust Shift Analysis")
    print("="*60)

    print("\n── By Failure Type ──")
    print(trust_shift_by_failure_type(df).to_string())

    print("\n── By Importance Level ──")
    print(trust_shift_by_importance(df).to_string())

    print("\n── By Agent ──")
    if "agent_name" in df.columns:
        print(trust_shift_by_agent(df).to_string())

    print("\n── Interaction: Failure Type × Importance ──")
    print(interaction_table(df).to_string())
    print("="*60)
