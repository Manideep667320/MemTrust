"""
src/analytics/anova.py
One-way and two-way ANOVA for trust_shift across failure types and importance levels.
"""
from __future__ import annotations
import pandas as pd
from src.shared.utils import get_logger

logger = get_logger(__name__)


def one_way_anova(df: pd.DataFrame, group_col: str, value_col: str = "trust_shift") -> dict:
    """One-way ANOVA: does trust_shift differ across failure types?"""
    try:
        from scipy import stats
        groups = [grp[value_col].dropna().values
                  for _, grp in df.groupby(group_col)]
        f_stat, p_val = stats.f_oneway(*groups)
        return {
            "test":    "one_way_anova",
            "group":   group_col,
            "F":       round(float(f_stat), 4),
            "p":       round(float(p_val), 6),
            "significant": p_val < 0.05,
        }
    except ImportError:
        logger.error("scipy not installed.")
        return {}


def two_way_anova(
    df: pd.DataFrame,
    factor_a: str = "failure_type",
    factor_b: str = "importance_level",
    value_col: str = "trust_shift",
) -> dict:
    """Two-way ANOVA with interaction term using OLS."""
    try:
        import statsmodels.formula.api as smf
        formula = f"{value_col} ~ C({factor_a}) + C({factor_b}) + C({factor_a}):C({factor_b})"
        model   = smf.ols(formula, data=df).fit()
        from statsmodels.stats.anova import anova_lm
        table = anova_lm(model, typ=2)
        return {
            "test":    "two_way_anova",
            "formula": formula,
            "table":   table.round(4).to_dict(),
        }
    except ImportError:
        logger.error("statsmodels not installed.")
        return {}
