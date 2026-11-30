"""
src/dataset/stratifier.py
Groups and summarises the dataset by key stratification variables.
Used by data_loader and experiment runner to ensure balance.
"""
from __future__ import annotations
import pandas as pd
from src.shared.utils import get_logger

logger = get_logger(__name__)


class DataStratifier:
    """Cross-tabulation and balance analysis for the MemTrust corpus."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def crosstab(
        self,
        row_col: str = "failure_type",
        col_col: str = "importance_level",
    ) -> pd.DataFrame:
        """Return cross-tabulation of two categorical columns."""
        return pd.crosstab(self.df[row_col], self.df[col_col])

    def balance_report(self) -> dict:
        """
        Summarise balance across the three key stratification axes:
        failure_type, importance_level, domain.
        """
        report = {}
        for col in ["failure_type", "importance_level", "domain"]:
            if col in self.df.columns:
                counts = self.df[col].value_counts()
                report[col] = {
                    "counts": counts.to_dict(),
                    "std":    round(float(counts.std()), 2),
                    "cv":     round(float(counts.std() / counts.mean()), 3),
                }
        return report

    def filter_by(self, **kwargs) -> pd.DataFrame:
        """
        Filter DataFrame by column=value pairs.
        Example: filter_by(failure_type="fabricated_fact", importance_level="high")
        """
        mask = pd.Series([True] * len(self.df), index=self.df.index)
        for col, val in kwargs.items():
            if col in self.df.columns:
                mask &= self.df[col] == val
        return self.df[mask].reset_index(drop=True)
