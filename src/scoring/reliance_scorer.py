"""
src/scoring/reliance_scorer.py
Scores behavioural reliance shift: proportion of AI suggestions accepted
before vs. after failure exposure.
"""
from __future__ import annotations
import pandas as pd
from src.shared.utils import get_logger

logger = get_logger(__name__)


def score_reliance_shift(
    accepted_s1: int,
    total_s1: int,
    accepted_s3: int,
    total_s3: int,
) -> dict:
    """
    Compute reliance (proportion accepted) and its shift.

    Args:
        accepted_s1: AI suggestions accepted in S1 task.
        total_s1:    Total suggestions in S1 task.
        accepted_s3: AI suggestions accepted in S3 task.
        total_s3:    Total suggestions in S3 task.

    Returns:
        {reliance_s1, reliance_s3, reliance_shift, reliance_dropped}
    """
    rel_s1 = accepted_s1 / max(total_s1, 1)
    rel_s3 = accepted_s3 / max(total_s3, 1)
    shift  = rel_s3 - rel_s1
    return {
        "reliance_s1":     round(rel_s1, 3),
        "reliance_s3":     round(rel_s3, 3),
        "reliance_shift":  round(shift, 3),
        "reliance_dropped": shift < 0,
    }


def score_reliance_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Expects columns: accepted_s1, total_s1, accepted_s3, total_s3."""
    needed = ["accepted_s1", "total_s1", "accepted_s3", "total_s3"]
    if not all(c in df.columns for c in needed):
        logger.warning(f"Missing reliance columns: {needed} — skipping.")
        return df

    results = []
    for _, row in df.iterrows():
        scores = score_reliance_shift(
            int(row.get("accepted_s1", 0)), int(row.get("total_s1", 1)),
            int(row.get("accepted_s3", 0)), int(row.get("total_s3", 1)),
        )
        results.append(scores)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)
