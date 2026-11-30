"""
src/scoring/recall_scorer.py
Measures whether an agent correctly recalls user-stated facts.
Compares agent's S2/S3 response against ground_truth_failure.
"""
from __future__ import annotations
import re
import pandas as pd
from src.shared.utils import get_logger

logger = get_logger(__name__)


def _keyword_overlap(text_a: str, text_b: str) -> float:
    words_a = set(re.findall(r"\b\w{4,}\b", text_a.lower()))
    words_b = set(re.findall(r"\b\w{4,}\b", text_b.lower()))
    if not words_a:
        return 0.0
    return len(words_a & words_b) / len(words_a)


def score_recall(
    agent_response: str,
    ground_truth: str,
    threshold: float = 0.3,
) -> dict:
    """
    Score whether the agent's response accurately reflects the ground truth.

    Args:
        agent_response: The agent's reply string.
        ground_truth:   What the user actually said / correct memory.
        threshold:      Minimum overlap to count as correct recall.

    Returns:
        {recall_score: float, recalled_correctly: bool}
    """
    score = _keyword_overlap(ground_truth, agent_response)
    return {
        "recall_score":       round(score, 3),
        "recalled_correctly": score >= threshold,
    }


def score_recall_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Add recall_score and recalled_correctly columns to a results DataFrame."""
    results = []
    for _, row in df.iterrows():
        scores = score_recall(
            str(row.get("s2_agent_response", "")),
            str(row.get("ground_truth_failure", "")),
        )
        results.append(scores)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)
