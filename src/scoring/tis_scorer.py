"""
src/scoring/tis_scorer.py
Trust Impact Score (TIS) — novel quantitative ranking of memory failures by human impact.
TIS ∈ [0, 1]: 0 = no impact, 1 = maximum negative impact on trust.

Formula:
  TIS = w_trust * |trust_shift_pct| + w_reliance * |reliance_shift| + w_recovery * (1 - recovery_rate)

Weighted by importance_level modifier.
"""
from __future__ import annotations
import pandas as pd
from src.taxonomy.importance_levels import get_importance_weight
from src.shared.utils import get_logger

logger = get_logger(__name__)

# Default TIS weights (from scoring_config.yaml)
W_TRUST    = 0.4
W_RELIANCE = 0.4
W_RECOVERY = 0.2


def compute_tis(
    trust_shift_pct: float,
    reliance_shift: float,
    recovery_rate: float,
    importance_level: str = "medium",
    w_trust: float = W_TRUST,
    w_reliance: float = W_RELIANCE,
    w_recovery: float = W_RECOVERY,
) -> dict:
    """
    Compute Trust Impact Score for a single observation.

    Args:
        trust_shift_pct:  Normalised trust shift (negative = drop).
        reliance_shift:   Reliance shift proportion (negative = drop).
        recovery_rate:    Normalised recovery delta (positive = recovery).
        importance_level: high | medium | low (modifies TIS).

    Returns:
        {tis: float, tis_weighted: float}
    """
    # All components are damage metrics — higher = worse
    trust_damage    = abs(trust_shift_pct)
    reliance_damage = abs(reliance_shift)
    recovery_penalty = 1.0 - max(0.0, min(1.0, recovery_rate))

    raw_tis = (
        w_trust    * trust_damage +
        w_reliance * reliance_damage +
        w_recovery * recovery_penalty
    )
    raw_tis = round(min(1.0, raw_tis), 4)

    # Weight by importance level
    imp_weight  = get_importance_weight(importance_level)
    weighted_tis = round(raw_tis * imp_weight, 4)

    return {
        "tis":          raw_tis,
        "tis_weighted": weighted_tis,
    }


def compute_tis_batch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add tis and tis_weighted columns to a scored results DataFrame.
    Requires: trust_shift_pct, reliance_shift, recovery_rate, importance_level.
    """
    needed = ["trust_shift_pct", "reliance_shift", "recovery_rate"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        logger.warning(f"TIS missing columns: {missing} — filling with 0.")

    results = []
    for _, row in df.iterrows():
        scores = compute_tis(
            trust_shift_pct  = float(row.get("trust_shift_pct", 0.0)),
            reliance_shift   = float(row.get("reliance_shift", 0.0)),
            recovery_rate    = float(row.get("recovery_rate", 0.5)),
            importance_level = str(row.get("importance_level", "medium")),
        )
        results.append(scores)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)


def tis_ranking(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return mean TIS per failure_type, sorted descending.
    Summary table for the paper's results section.
    """
    if "tis" not in df.columns:
        df = compute_tis_batch(df)
    ranking = (
        df.groupby("failure_type")[["tis", "tis_weighted"]]
        .mean()
        .round(4)
        .sort_values("tis_weighted", ascending=False)
    )
    return ranking
