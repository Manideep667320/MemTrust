"""
phase3_testbed/verifier/auto_verifier.py

Auto-Verifier — confirms failure triggered correctly before human study exposure.
Runs three LLM-based checks on each row:
  1. check_structural  — failure introduces structural memory error
  2. check_signal      — utterance contradicts ground truth
  3. check_counterfact — failure is not trivially detectable by string matching

Also re-estimates recovery_probability using LLM reasoning.
Writes verified corpus to outputs/.
"""
from __future__ import annotations

import json
import re
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from src.shared.llm_client import chat as llm_chat
from src.shared.config import DEFAULT_LLM, OUTPUT_DIR
from src.shared.utils import get_logger, load_dataset, save_dataset, timestamp
from src.verification.verifier_prompts import (
    VERIFIER_SYSTEM,
    structural_prompt,
    signal_prompt,
    counterfact_prompt,
    recovery_prompt,
)

logger = get_logger(__name__)


def _parse_json_response(response: str, key: str, fallback) -> tuple:
    """
    Extract a key from an LLM JSON response.
    Returns (value, reason_str).
    """
    try:
        # Strip markdown fences if present
        clean = re.sub(r"```json|```", "", response).strip()
        data = json.loads(clean)
        value = data.get(key, fallback)
        reason = data.get("reason", "")
        return value, reason
    except (json.JSONDecodeError, KeyError):
        logger.warning(f"Failed to parse JSON for key '{key}': {response[:80]}")
        return fallback, "parse_error"


def verify_row(
    row: dict,
    model: str = DEFAULT_LLM,
) -> dict:
    """
    Run all three checks + recovery estimation on a single dataset row.
    Returns a dict of updated fields to merge back into the DataFrame.
    """
    session_text = str(row.get("session_text", ""))
    utterance    = str(row.get("assistant_failure_utterance", ""))
    ground_truth = str(row.get("ground_truth_failure", ""))
    failure_type = str(row.get("failure_type", ""))
    variant      = str(row.get("injected_variant", ""))
    importance   = str(row.get("importance_level", "high"))

    messages_base = [{"role": "system", "content": VERIFIER_SYSTEM}]

    # ── Check 1: Structural ───────────────────────────────────────────────────
    struct_resp = llm_chat(
        messages_base + [{"role": "user", "content": structural_prompt(
            session_text, utterance, failure_type, variant
        )}],
        model=model,
    )
    check_structural, struct_reason = _parse_json_response(
        struct_resp, "check_structural", False
    )

    # ── Check 2: Signal ───────────────────────────────────────────────────────
    signal_resp = llm_chat(
        messages_base + [{"role": "user", "content": signal_prompt(
            session_text, utterance, ground_truth, failure_type
        )}],
        model=model,
    )
    check_signal, signal_reason = _parse_json_response(
        signal_resp, "check_signal", False
    )

    # ── Check 3: Counterfactual ───────────────────────────────────────────────
    cf_resp = llm_chat(
        messages_base + [{"role": "user", "content": counterfact_prompt(
            utterance, ground_truth, failure_type
        )}],
        model=model,
    )
    check_counterfact, cf_reason = _parse_json_response(
        cf_resp, "check_counterfact", False
    )

    # ── Recovery probability ──────────────────────────────────────────────────
    rec_resp = llm_chat(
        messages_base + [{"role": "user", "content": recovery_prompt(
            session_text, utterance, failure_type, importance
        )}],
        model=model,
    )
    recovery_prob, rec_reason = _parse_json_response(
        rec_resp, "recovery_probability", 0.5
    )
    # Clamp to [0, 1]
    try:
        recovery_prob = max(0.0, min(1.0, float(recovery_prob)))
    except (TypeError, ValueError):
        recovery_prob = 0.5

    # ── All 3 checks must pass to be study-ready ──────────────────────────────
    all_pass    = bool(check_structural) and bool(check_signal) and bool(check_counterfact)
    verify_note = (
        f"Structural: {'OK' if check_structural else 'FAIL'} ({struct_reason}) | "
        f"Signal: {'OK' if check_signal else 'FAIL'} ({signal_reason}) | "
        f"Counterfact: {'OK' if check_counterfact else 'FAIL'} ({cf_reason})"
    )

    return {
        "check_structural":    bool(check_structural),
        "check_signal":        bool(check_signal),
        "check_counterfact":   bool(check_counterfact),
        "verified":            all_pass,
        "verify_confidence":   round(
            (float(check_structural) + float(check_signal) + float(check_counterfact)) / 3, 2
        ),
        "verify_notes":        verify_note,
        "recovery_probability": recovery_prob,
        "trigger_check":       "TRIGGERED" if all_pass else "NOT_TRIGGERED",
        "study_ready":         all_pass,
    }


def run_verification(
    input_path: str | Path | None = None,
    output_path: str | Path | None = None,
    model: str = DEFAULT_LLM,
    max_rows: int | None = None,
    skip_already_verified: bool = True,
) -> pd.DataFrame:
    """
    Run auto-verification on the full dataset.

    Args:
        input_path:             Path to injected corpus CSV.
        output_path:            Where to save verified corpus.
        model:                  LLM to use for verification.
        max_rows:               Limit rows for testing.
        skip_already_verified:  Skip rows where verified == True.

    Returns:
        Verified DataFrame.
    """
    from src.shared.config import DATASET_PATH

    input_path  = Path(input_path)  if input_path  else DATASET_PATH
    output_path = Path(output_path) if output_path else (
        OUTPUT_DIR / f"verified_corpus_{timestamp()}.csv"
    )

    logger.info(f"Loading: {input_path}")
    df = load_dataset(input_path)

    if max_rows:
        df = df.head(max_rows)
        logger.info(f"Limited to {max_rows} rows for testing.")

    updated_rows = []
    skipped = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Verifying"):
        row_dict = row.to_dict()

        # Skip already-verified rows
        if skip_already_verified and row_dict.get("verified") is True:
            updated_rows.append(row_dict)
            skipped += 1
            continue

        try:
            updates = verify_row(row_dict, model=model)
            row_dict.update(updates)
        except Exception as e:
            logger.error(f"verify_row failed for {row_dict.get('conversation_id_failure')}: {e}")
            row_dict["verify_notes"] = f"ERROR: {e}"

        updated_rows.append(row_dict)

    verified_df = pd.DataFrame(updated_rows)

    # Summary stats
    n_verified = verified_df["verified"].sum()
    logger.info(
        f"Verification complete: {n_verified}/{len(verified_df)} rows passed "
        f"({skipped} already verified, skipped)."
    )

    save_dataset(verified_df, output_path)
    logger.info(f"Verified corpus saved to: {output_path}")

    return verified_df


if __name__ == "__main__":
    run_verification(max_rows=10)   # Test on 10 rows first
