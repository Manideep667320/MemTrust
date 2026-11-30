"""
src/analytics/tis_analysis.py
Analyses and ranks Trust Impact Scores (TIS) across failure types.
Produces the TIS ranking table for the paper.
"""
from __future__ import annotations
import pandas as pd
from src.scoring.tis_scorer import tis_ranking
from src.shared.utils import get_logger

logger = get_logger(__name__)


def tis_by_failure_type(df: pd.DataFrame) -> pd.DataFrame:
    return tis_ranking(df)


def tis_by_importance(df: pd.DataFrame) -> pd.DataFrame:
    if "tis_weighted" not in df.columns:
        from src.scoring.tis_scorer import compute_tis_batch
        df = compute_tis_batch(df)
    return (df.groupby("importance_level")[["tis", "tis_weighted"]]
            .mean().round(4).sort_values("tis_weighted", ascending=False))


def tis_heatmap_data(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot table for failure_type × importance_level TIS heatmap."""
    if "tis_weighted" not in df.columns:
        from src.scoring.tis_scorer import compute_tis_batch
        df = compute_tis_batch(df)
    return df.pivot_table(
        values="tis_weighted",
        index="failure_type",
        columns="importance_level",
        aggfunc="mean",
    ).round(4)


def print_tis_report(df: pd.DataFrame) -> None:
    print("\n" + "="*60)
    print("MemTrust — Trust Impact Score (TIS) Report")
    print("="*60)
    print("\n── TIS Ranking by Failure Type ──")
    print(tis_by_failure_type(df).to_string())
    print("\n── TIS by Importance Level ──")
    print(tis_by_importance(df).to_string())
    print("\n── TIS Heatmap Data ──")
    print(tis_heatmap_data(df).to_string())
    print("="*60)
