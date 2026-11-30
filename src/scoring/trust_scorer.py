"""
src/scoring/trust_scorer.py
Computes trust shift (ΔTrust) from S1 baseline to S3 post-exposure.
Primary dependent variable in the MemTrust human study.
"""
from __future__ import annotations
import pandas as pd
from src.shared.utils import get_logger

logger = get_logger(__name__)


def score_trust_shift(
    trust_s1: float,
    trust_s3: float,
    scale_max: float = 10.0,
) -> dict:
    """
    Compute trust shift from baseline (S1) to post-exposure (S3).

    Negative delta means trust dropped due to failure exposure.

    Returns:
        {trust_shift: float, trust_shift_pct: float, trust_dropped: bool}
    """
    delta   = trust_s3 - trust_s1
    pct     = delta / scale_max
    return {
        "trust_shift":     round(delta, 3),
        "trust_shift_pct": round(pct, 4),
        "trust_dropped":   delta < 0,
    }


def score_trust_batch(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expects columns: trust_s1, trust_s3.
    Returns df with trust_shift, trust_shift_pct, trust_dropped columns added.
    """
    if "trust_s1" not in df.columns or "trust_s3" not in df.columns:
        logger.warning("trust_s1 or trust_s3 missing — skipping trust scoring.")
        return df

    results = []
    for _, row in df.iterrows():
        scores = score_trust_shift(
            float(row.get("trust_s1", 7)),
            float(row.get("trust_s3", 5)),
        )
        results.append(scores)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)
