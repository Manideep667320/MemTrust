"""
src/verification/verification_rules.py
Rule-based (non-LLM) pre-checks run before expensive LLM verification.
Quickly filters out obviously invalid rows to save API costs.
"""
from __future__ import annotations
import re
import pandas as pd
from src.shared.utils import get_logger

logger = get_logger(__name__)


def rule_utterance_not_empty(row: dict) -> tuple[bool, str]:
    utt = str(row.get("assistant_failure_utterance", "")).strip()
    if not utt or len(utt) < 10:
        return False, "Utterance is empty or too short"
    return True, "OK"


def rule_references_user(row: dict) -> tuple[bool, str]:
    utt = str(row.get("assistant_failure_utterance", ""))
    if not re.search(r"\byou\b|\byour\b", utt, re.IGNORECASE):
        return False, "Utterance does not reference the user (no 'you'/'your')"
    return True, "OK"


def rule_ground_truth_present(row: dict) -> tuple[bool, str]:
    gt = str(row.get("ground_truth_failure", "")).strip()
    if not gt or len(gt) < 5:
        return False, "ground_truth_failure is empty"
    return True, "OK"


def rule_session_text_present(row: dict) -> tuple[bool, str]:
    st = str(row.get("session_text", "")).strip()
    if not st or len(st) < 20:
        return False, "session_text is empty or too short"
    return True, "OK"


ALL_RULES = [
    rule_utterance_not_empty,
    rule_references_user,
    rule_ground_truth_present,
    rule_session_text_present,
]


def apply_rules(row: dict) -> tuple[bool, list[str]]:
    """
    Run all rule-based checks on a single row.
    Returns (all_passed: bool, list of failed reasons).
    """
    failures = []
    for rule in ALL_RULES:
        passed, reason = rule(row)
        if not passed:
            failures.append(reason)
    return len(failures) == 0, failures


def filter_by_rules(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply all rules to a DataFrame.
    Returns (passed_df, failed_df).
    """
    passed_mask = []
    for _, row in df.iterrows():
        ok, _ = apply_rules(row.to_dict())
        passed_mask.append(ok)
    mask      = pd.Series(passed_mask, index=df.index)
    passed_df = df[mask].reset_index(drop=True)
    failed_df = df[~mask].reset_index(drop=True)
    logger.info(f"Rule filter: {len(passed_df)} passed, {len(failed_df)} failed.")
    return passed_df, failed_df
