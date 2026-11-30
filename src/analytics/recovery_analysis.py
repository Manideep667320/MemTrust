"""
src/analytics/recovery_analysis.py
Analyses trust recovery patterns across failure types and importance levels.
"""
from __future__ import annotations
import pandas as pd
from src.shared.utils import get_logger

logger = get_logger(__name__)


def recovery_rate_by_type(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby("failure_type")["recovery_rate"]
            .agg(["mean", "std", "count"])
            .round(3)
            .sort_values("mean", ascending=False))


def recovery_rate_by_importance(df: pd.DataFrame) -> pd.DataFrame:
    return (df.groupby("importance_level")["recovery_rate"]
            .agg(["mean", "std"])
            .round(3))


def partial_recovery_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identify rows where trust partially recovered (0 < delta_trust < original drop).
    Useful for understanding under what conditions trust partially rebounds.
    """
    if "delta_trust" not in df.columns or "trust_shift" not in df.columns:
        logger.warning("delta_trust or trust_shift not found.")
        return df
    partial = df[(df["delta_trust"] > 0) & (df["delta_trust"] < abs(df["trust_shift"]))]
    return partial[["failure_type", "importance_level", "trust_shift", "delta_trust", "recovery_rate"]]
