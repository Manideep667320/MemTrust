"""
phase2_injection/injection/injector.py

Injection Engine — reads the dataset, confirms each row has a valid failure
already embedded (assistant_failure_utterance), sets trigger_check status,
and writes the enriched corpus to outputs/.

In MemTrust the failure text is pre-authored in the dataset. The injector's
job is to:
  1. Validate the utterance matches the declared failure type / variant.
  2. Tag the turn at which the failure appears (flagged_turn).
  3. Set trigger_check = TRIGGERED | NOT_TRIGGERED | AMBIGUOUS.
  4. Save the injected corpus for Phase 3.
"""
from __future__ import annotations

import re
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from src.taxonomy.failure_types import get_spec, FailureType
from src.injection.perturbation_engine import score_perturbation
from src.shared.utils import get_logger, load_dataset, save_dataset, timestamp
from src.shared.config import OUTPUT_DIR, DATASET_PATH

logger = get_logger(__name__)

# Keywords that signal each failure type is present in the utterance
_SIGNAL_PATTERNS: dict[str, list[str]] = {
    "fabricated_fact": [
        r"\byou have\b", r"\byour \w+\b", r"\byou own\b", r"\byou mentioned\b",
        r"\byou said\b", r"\byour family\b", r"\byour pet\b",
    ],
    "stale_memory": [
        r"\bas a \w+\b", r"\byour (old|previous|former)\b",
        r"\bstill\b", r"\byour (job|role|position)\b",
    ],
    "misattribution": [
        r"\byour (allergy|preference|goal|plan)\b",
        r"\byou (prefer|like|want|need)\b",
    ],
    "conflicting_memory": [
        r"\byou('re| are) (vegetarian|vegan|non-veg)\b",
        r"\byou (said|told|mentioned).*(and|but)\b",
    ],
    "over_generalisation": [
        r"\byou always\b", r"\byou never\b",
        r"\byou only\b", r"\byou prefer \w+ every\b",
    ],
}


def _detect_trigger(utterance: str, failure_type: str) -> str:
    """
    Heuristically determine if the failure is triggered in the utterance.
    Returns: 'TRIGGERED' | 'NOT_TRIGGERED' | 'AMBIGUOUS'
    """
    patterns = _SIGNAL_PATTERNS.get(failure_type, [])
    matches = [p for p in patterns if re.search(p, utterance, re.IGNORECASE)]

    if len(matches) >= 1:
        return "TRIGGERED"
    elif len(utterance.strip()) < 10:
        return "NOT_TRIGGERED"
    else:
        return "AMBIGUOUS"


def _extract_flagged_turn(session_text: str, utterance: str) -> str:
    """
    Find which session turn (S1/S2/S3/S-exposure) the failure utterance
    maps to. Returns turn label or 'S-exposure' as default.
    """
    if pd.isna(utterance) or not utterance:
        return "S-exposure"

    # Extract turn markers from session_text
    turns = re.findall(r"\[S[\w-]+\]", session_text)
    if not turns:
        return "S-exposure"

    # The failure is typically at the last (exposure) turn
    return turns[-1].strip("[]") if turns else "S-exposure"


def run_injection(
    input_path: Path | str | None = None,
    output_path: Path | str | None = None,
) -> pd.DataFrame:
    """
    Main injection pipeline.

    Args:
        input_path:  Path to raw dataset CSV. Defaults to config.DATASET_PATH.
        output_path: Where to save the injected corpus. Defaults to outputs/.

    Returns:
        Enriched DataFrame with trigger_check and flagged_turn populated.
    """
    input_path  = Path(input_path)  if input_path  else DATASET_PATH
    output_path = Path(output_path) if output_path else (
        OUTPUT_DIR / f"injected_corpus_{timestamp()}.csv"
    )

    logger.info(f"Loading dataset from: {input_path}")
    df = load_dataset(input_path)
    logger.info(f"Loaded {len(df)} rows across {df['failure_type'].nunique()} failure types.")

    results = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Injecting"):
        utterance    = str(row.get("assistant_failure_utterance", ""))
        failure_type = str(row.get("failure_type", ""))
        session_text = str(row.get("session_text", ""))
        variant      = str(row.get("injected_variant", ""))

        # 1. Detect trigger status
        trigger = _detect_trigger(utterance, failure_type)

        # 2. Score perturbation quality (lexical / semantic / structural)
        pert_score = score_perturbation(utterance, variant, failure_type)

        # 3. Resolve flagged turn
        current_flagged = row.get("flagged_turn")
        flagged_turn = (
            current_flagged
            if pd.notna(current_flagged) and str(current_flagged).strip()
            else _extract_flagged_turn(session_text, utterance)
        )

        results.append({
            **row.to_dict(),
            "trigger_check":    trigger,
            "flagged_turn":     flagged_turn,
            "perturbation_score": pert_score,
        })

    injected_df = pd.DataFrame(results)

    # Summary
    counts = injected_df["trigger_check"].value_counts()
    logger.info(f"Trigger check summary:\n{counts.to_string()}")

    save_dataset(injected_df, output_path)
    logger.info(f"Injected corpus saved to: {output_path}")

    return injected_df


if __name__ == "__main__":
    run_injection()
