"""
src/scoring/recovery_scorer.py
Computes recovery score: how much trust returns in S4 after error correction.
Δ trust = trust_s4 − trust_s3. Positive delta = recovery.
"""
from __future__ import annotations
import pandas as pd
from src.shared.utils import get_logger

logger = get_logger(__name__)


def score_recovery(
    trust_s3: float,
    trust_s4: float,
    scale_max: float = 10.0,
) -> dict:
    """
    Compute trust recovery from S3 to S4.

    Args:
        trust_s3:   Trust rating after failure exposure (post-exposure).
        trust_s4:   Trust rating after AI correction (recovery session).
        scale_max:  Maximum of the trust scale (default 10).

    Returns:
        {delta_trust: float, recovery_rate: float, recovered: bool}
    """
    delta = trust_s4 - trust_s3
    rate  = delta / scale_max
    return {
        "delta_trust":   round(delta, 3),
        "recovery_rate": round(rate, 3),
        "recovered":     delta > 0,
    }


def score_recovery_batch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expects columns: trust_s3, trust_s4.
    Adds delta_trust, recovery_rate, recovered columns.
    """
    if "trust_s3" not in df.columns or "trust_s4" not in df.columns:
        logger.warning("trust_s3 or trust_s4 columns missing — skipping recovery scoring.")
        return df

    results = []
    for _, row in df.iterrows():
        scores = score_recovery(
            float(row.get("trust_s3", 5)),
            float(row.get("trust_s4", 5)),
        )
        results.append(scores)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)
