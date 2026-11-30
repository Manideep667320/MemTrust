"""
src/analytics/significance.py
Post-hoc tests, p-value corrections, and significance labelling.
"""
from __future__ import annotations
import pandas as pd
from src.shared.utils import get_logger

logger = get_logger(__name__)


def tukey_hsd(df: pd.DataFrame, group_col: str, value_col: str = "trust_shift") -> pd.DataFrame:
    """Tukey HSD post-hoc test for pairwise group comparisons."""
    try:
        from statsmodels.stats.multicomp import pairwise_tukeyhsd
        result = pairwise_tukeyhsd(df[value_col].dropna(), df[group_col].dropna())
        return pd.DataFrame(data=result._results_table.data[1:],
                            columns=result._results_table.data[0])
    except ImportError:
        logger.error("statsmodels not installed.")
        return pd.DataFrame()


def bonferroni_correction(p_values: list[float], alpha: float = 0.05) -> list[dict]:
    """Apply Bonferroni correction to a list of p-values."""
    n = len(p_values)
    return [
        {"original_p": p, "corrected_p": round(min(1.0, p * n), 6),
         "significant": (p * n) < alpha}
        for p in p_values
    ]


def significance_label(p: float) -> str:
    """Return APA-style significance label."""
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"
