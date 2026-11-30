"""
src/dataset/statistics.py
Descriptive statistics for the MemTrust corpus.
Prints summary tables used in the paper's Data section.
"""
from __future__ import annotations
import pandas as pd
from src.shared.utils import get_logger

logger = get_logger(__name__)


def describe_corpus(df: pd.DataFrame) -> None:
    """Print a full descriptive summary of the dataset."""
    print(f"\n{'='*60}")
    print("MemTrust Dataset — Descriptive Statistics")
    print(f"{'='*60}")
    print(f"Total rows:    {len(df):,}")
    print(f"Columns:       {len(df.columns)}")

    cat_cols = ["failure_type", "failure_stage", "importance_level",
                "domain", "trigger_check", "study_ready", "verified"]
    for col in cat_cols:
        if col in df.columns:
            print(f"\n── {col} ──")
            print(df[col].value_counts().to_string())

    num_cols = ["trust_damage_prediction", "recovery_probability",
                "label_confidence", "verify_confidence"]
    for col in num_cols:
        if col in df.columns:
            print(f"\n── {col} ──")
            print(df[col].describe().round(3).to_string())

    print(f"\n── Cross-tab: failure_type × importance_level ──")
    if "failure_type" in df.columns and "importance_level" in df.columns:
        print(pd.crosstab(df["failure_type"], df["importance_level"]).to_string())
    print(f"{'='*60}\n")
