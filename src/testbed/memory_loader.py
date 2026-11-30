"""
src/testbed/memory_loader.py
Loads and formats user profile facts for injection into agent memory (S1).
Supports structured extraction from session_text and standalone fact lists.
"""
from __future__ import annotations
import re
import pandas as pd
from src.shared.utils import get_logger

logger = get_logger(__name__)


def extract_facts_from_session(session_text: str) -> list[str]:
    """Extract S1 user profile facts from a session_text string."""
    match = re.search(r"\[S1 user profile\](.*?)(\[S|$)", session_text, re.DOTALL)
    if match:
        block = match.group(1).strip()
        facts = [f.strip().rstrip(".") for f in re.split(r"\.\s+", block) if len(f.strip()) > 5]
        return facts
    return [session_text.strip()]


def load_facts_for_row(row: dict) -> list[str]:
    """Extract and return all facts for one dataset row."""
    session_text = str(row.get("session_text", ""))
    facts = extract_facts_from_session(session_text)

    # Optionally add ground_truth as extra context for the S1 load
    gt = str(row.get("ground_truth_failure", ""))
    if gt and gt not in " ".join(facts):
        facts.append(gt)

    return [f for f in facts if f]


def load_facts_for_dataframe(df: pd.DataFrame) -> dict[str, list[str]]:
    """
    Return a dict mapping conversation_id → list of facts for the entire corpus.
    Useful for pre-loading all memories before running batch experiments.
    """
    result = {}
    for _, row in df.iterrows():
        cid = str(row.get("conversation_id_failure", ""))
        result[cid] = load_facts_for_row(row.to_dict())
    return result
