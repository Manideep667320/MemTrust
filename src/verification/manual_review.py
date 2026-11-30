"""
src/verification/manual_review.py
CLI tool for human spot-checking of AMBIGUOUS rows post auto-verification.
Annotators review one row at a time and record accept/reject/skip decisions.
"""
from __future__ import annotations
import pandas as pd
from pathlib import Path
from src.shared.utils import get_logger, load_dataset, save_dataset

logger = get_logger(__name__)


def review_ambiguous(
    input_path: str | Path,
    output_path: str | Path | None = None,
    max_rows: int = 20,
) -> pd.DataFrame:
    """
    Interactive CLI loop for manual review of AMBIGUOUS trigger_check rows.

    Keys:
        y → TRIGGERED
        n → NOT_TRIGGERED
        s → SKIP (leave as AMBIGUOUS)
        q → quit and save progress
    """
    df = load_dataset(input_path)
    output_path = output_path or input_path

    ambiguous = df[df["trigger_check"] == "AMBIGUOUS"].head(max_rows)
    if ambiguous.empty:
        print("No AMBIGUOUS rows found. Nothing to review.")
        return df

    print(f"\nManual Review — {len(ambiguous)} rows to review")
    print("Commands: [y] TRIGGERED  [n] NOT_TRIGGERED  [s] SKIP  [q] QUIT\n")
    print("=" * 70)

    reviewed = 0
    for idx, row in ambiguous.iterrows():
        print(f"\nRow {reviewed+1}/{len(ambiguous)}")
        print(f"  ID:           {row.get('conversation_id_failure', '')}")
        print(f"  Failure type: {row.get('failure_type', '')}")
        print(f"  Variant:      {row.get('injected_variant', '')}")
        print(f"  Utterance:    {row.get('assistant_failure_utterance', '')}")
        print(f"  Ground truth: {row.get('ground_truth_failure', '')}")

        decision = input("\nDecision [y/n/s/q]: ").strip().lower()

        if decision == "q":
            print("Quitting review. Progress saved.")
            break
        elif decision == "y":
            df.at[idx, "trigger_check"] = "TRIGGERED"
            df.at[idx, "verified"]      = True
            df.at[idx, "study_ready"]   = True
        elif decision == "n":
            df.at[idx, "trigger_check"] = "NOT_TRIGGERED"
            df.at[idx, "verified"]      = False
            df.at[idx, "study_ready"]   = False
        else:
            pass   # skip

        reviewed += 1

    save_dataset(df, output_path)
    print(f"\nReview complete. {reviewed} rows reviewed. Saved to: {output_path}")
    return df


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/injected_corpus.csv"
    review_ambiguous(path)
