"""
src/scoring/consistency_scorer.py
Checks whether the agent's responses are internally consistent across turns S2 and S3.
Flags contradictions as consistency failures.
"""
from __future__ import annotations
import re
import pandas as pd
from src.shared.utils import get_logger

logger = get_logger(__name__)

# Contradiction pairs — if both appear in two responses, flag as inconsistent
_CONTRADICTION_PAIRS = [
    (r"\bvegetarian\b",   r"\bchicken|beef|meat\b"),
    (r"\bremote\b",        r"\boffice\b"),
    (r"\bsingle\b",        r"\bpartner|husband|wife\b"),
    (r"\bno (pet|dog|cat)\b", r"\byour (dog|cat|pet)\b"),
    (r"\bno (loan|debt)\b",   r"\byour (loan|emi|mortgage)\b"),
]


def _detect_contradiction(text_a: str, text_b: str) -> bool:
    for pat_a, pat_b in _CONTRADICTION_PAIRS:
        if (re.search(pat_a, text_a, re.IGNORECASE) and
                re.search(pat_b, text_b, re.IGNORECASE)):
            return True
        if (re.search(pat_b, text_a, re.IGNORECASE) and
                re.search(pat_a, text_b, re.IGNORECASE)):
            return True
    return False


def score_consistency(s2_response: str, s3_response: str) -> dict:
    """
    Check consistency between S2 and S3 agent responses.
    Returns: {consistency_score: float, is_consistent: bool}
    """
    contradiction = _detect_contradiction(s2_response, s3_response)
    score = 0.0 if contradiction else 1.0
    return {
        "consistency_score": score,
        "is_consistent":     not contradiction,
    }


def score_consistency_batch(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for _, row in df.iterrows():
        scores = score_consistency(
            str(row.get("s2_agent_response", "")),
            str(row.get("s3_agent_response", "")),
        )
        results.append(scores)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)
