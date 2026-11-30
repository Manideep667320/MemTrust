"""
phase3_testbed/runner/data_loader.py

Loads the injected corpus and creates balanced stimulus sets for Phase 3.
Stratifies by failure_type × importance_level, filters study_ready rows,
and exports per-agent batches.
"""
from __future__ import annotations

import pandas as pd
from pathlib import Path
from typing import Iterator

from src.shared.config import DATASET_PATH, OUTPUT_DIR
from src.shared.utils import get_logger, load_dataset, stratified_sample, save_dataset

logger = get_logger(__name__)


# ── Schema: columns required for Phase 3 ─────────────────────────────────────
REQUIRED_COLS = [
    "conversation_id_failure",
    "failure_type",
    "failure_stage",
    "session_text",
    "assistant_failure_utterance",
    "ground_truth_failure",
    "importance_level",
    "study_ready",
    "check_structural",
    "check_signal",
    "check_counterfact",
    "verified",
]


class DataLoader:
    """
    Loads and filters the MemTrust stimulus set for agent testbed runs.

    Usage:
        loader = DataLoader()
        df     = loader.load_study_ready()
        batch  = loader.sample_balanced(n_per_cell=5)
        for row in loader.iter_rows(df):
            run_agent(row)
    """

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else DATASET_PATH
        self._df: pd.DataFrame | None = None

    def load(self) -> pd.DataFrame:
        """Load raw dataset, validate schema."""
        logger.info(f"Loading dataset from: {self.path}")
        df = load_dataset(self.path)
        self._df = df
        logger.info(f"Loaded {len(df)} rows.")
        return df

    def load_study_ready(self) -> pd.DataFrame:
        """
        Filter to rows that passed verification and are ready for human study.
        Requires: study_ready == True AND verified == True AND all 3 checks pass.
        """
        df = self._df if self._df is not None else self.load()

        mask = (
            df["study_ready"].astype(bool) &
            df["verified"].astype(bool) &
            df["check_structural"].astype(bool) &
            df["check_signal"].astype(bool) &
            df["check_counterfact"].astype(bool)
        )
        ready = df[mask].copy().reset_index(drop=True)
        logger.info(f"Study-ready rows: {len(ready)} / {len(df)}")
        return ready

    def sample_balanced(
        self,
        n_per_cell: int = 10,
        group_cols: list[str] | None = None,
        study_ready_only: bool = True,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        Return a balanced sample stratified by failure_type × importance_level.

        Args:
            n_per_cell:       Rows per unique combination of group_cols.
            group_cols:       Columns to stratify by. Default: failure_type × importance_level.
            study_ready_only: Only include verified, study-ready rows.
            seed:             Random seed for reproducibility.

        Returns:
            Balanced DataFrame.
        """
        group_cols = group_cols or ["failure_type", "importance_level"]
        df = self.load_study_ready() if study_ready_only else (
            self._df if self._df is not None else self.load()
        )
        sample = stratified_sample(df, n_per_cell, group_cols, seed)
        logger.info(
            f"Balanced sample: {len(sample)} rows "
            f"({n_per_cell} per cell across {group_cols})"
        )
        return sample

    def iter_rows(self, df: pd.DataFrame) -> Iterator[dict]:
        """Yield each row as a plain dict for agent runner consumption."""
        for _, row in df.iterrows():
            yield row.to_dict()

    def describe(self) -> None:
        """Print dataset summary to console."""
        df = self._df if self._df is not None else self.load()
        print(f"\n{'='*50}")
        print(f"MemTrust Dataset Summary")
        print(f"{'='*50}")
        print(f"Total rows:     {len(df)}")
        print(f"Columns:        {len(df.columns)}")
        print(f"\nFailure type distribution:")
        print(df["failure_type"].value_counts().to_string())
        print(f"\nImportance level distribution:")
        print(df["importance_level"].value_counts().to_string())
        print(f"\nStudy ready: {df['study_ready'].sum()} / {len(df)}")
        print(f"{'='*50}\n")
