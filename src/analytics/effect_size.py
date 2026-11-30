"""
src/analytics/effect_size.py
Cohen's d, eta-squared, and partial eta-squared effect size calculations.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def cohens_d(group_a: pd.Series, group_b: pd.Series) -> float:
    """Cohen's d for two independent groups."""
    mean_diff = group_a.mean() - group_b.mean()
    pooled_sd = np.sqrt((group_a.std()**2 + group_b.std()**2) / 2)
    return round(float(mean_diff / pooled_sd) if pooled_sd > 0 else 0.0, 4)


def eta_squared(ss_effect: float, ss_total: float) -> float:
    """η² = SS_effect / SS_total"""
    return round(ss_effect / ss_total, 4) if ss_total > 0 else 0.0


def partial_eta_squared(ss_effect: float, ss_error: float) -> float:
    """η²p = SS_effect / (SS_effect + SS_error)"""
    denom = ss_effect + ss_error
    return round(ss_effect / denom, 4) if denom > 0 else 0.0


def effect_size_label(d: float) -> str:
    """Cohen's d interpretation: small < 0.2 < medium < 0.5 < large < 0.8"""
    d = abs(d)
    if d < 0.2:  return "negligible"
    if d < 0.5:  return "small"
    if d < 0.8:  return "medium"
    return "large"
