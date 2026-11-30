"""
src/analytics/regression.py
Mixed-effects regression: predict trust_shift from failure_type, importance_level, agent.
Primary statistical model for the MemTrust paper (Phase 5).
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from src.shared.utils import get_logger

logger = get_logger(__name__)


def run_mixed_effects_regression(
    df: pd.DataFrame,
    dependent: str = "trust_shift",
    fixed_effects: list[str] | None = None,
    group_col: str = "participant_id",
) -> dict:
    """
    Fit a linear mixed-effects model predicting trust_shift.

    Fixed effects: failure_type, importance_level, agent_name (categorical)
    Random effects: participant_id (between-subjects grouping)

    Returns:
        {summary: str, coefficients: dict, aic: float, bic: float}
    """
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        logger.error("statsmodels not installed. Run: pip install statsmodels")
        return {}

    fixed_effects = fixed_effects or ["failure_type", "importance_level", "agent_name"]

    # Encode categoricals
    df = df.copy()
    for col in fixed_effects:
        if col in df.columns and df[col].dtype == object:
            df[col] = pd.Categorical(df[col])

    # Build formula
    predictors = " + ".join(f"C({c})" if df[c].dtype.name == "category" else c
                             for c in fixed_effects if c in df.columns)
    formula    = f"{dependent} ~ {predictors}"

    if group_col not in df.columns:
        logger.warning(f"Group column '{group_col}' not found — running OLS instead.")
        import statsmodels.formula.api as smf
        model  = smf.ols(formula, data=df).fit()
        return {
            "summary":      model.summary().as_text(),
            "coefficients": model.params.to_dict(),
            "aic":          round(model.aic, 2),
            "bic":          round(model.bic, 2),
        }

    model = smf.mixedlm(formula, df, groups=df[group_col]).fit()
    return {
        "summary":      model.summary().as_text(),
        "coefficients": model.params.to_dict(),
        "aic":          round(model.aic, 2) if hasattr(model, "aic") else None,
    }
