"""
src/dataset/sampler.py
Stratified sampling and split utilities for building balanced stimulus sets.
"""
from __future__ import annotations
import pandas as pd
from src.shared.utils import get_logger, stratified_sample

logger = get_logger(__name__)


class DataSampler:
    """Builds balanced train/test/study splits from the verified corpus."""

    def __init__(self, df: pd.DataFrame, seed: int = 42):
        self.df   = df
        self.seed = seed

    def balanced_stimulus_set(
        self,
        n_per_cell: int = 10,
        group_cols: list[str] | None = None,
        study_ready_only: bool = True,
    ) -> pd.DataFrame:
        """
        Return a balanced set stratified by failure_type × importance_level.
        Used to build the Phase 3 verified stimulus set.
        """
        group_cols = group_cols or ["failure_type", "importance_level"]
        df = self.df
        if study_ready_only and "study_ready" in df.columns:
            df = df[df["study_ready"].astype(bool)]
        sample = stratified_sample(df, n_per_cell, group_cols, self.seed)
        logger.info(
            f"Balanced stimulus set: {len(sample)} rows "
            f"({n_per_cell}/cell × {group_cols})"
        )
        return sample

    def train_test_split(
        self,
        test_frac: float = 0.2,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Simple random split for evaluation purposes."""
        test  = self.df.sample(frac=test_frac, random_state=self.seed)
        train = self.df.drop(test.index)
        logger.info(f"Split: {len(train)} train / {len(test)} test")
        return train.reset_index(drop=True), test.reset_index(drop=True)

    def per_agent_batches(
        self,
        agents: list[str],
        n_per_agent: int = 50,
    ) -> dict[str, pd.DataFrame]:
        """
        Assign non-overlapping row subsets to each agent for parallel runs.
        Returns dict[agent_name → DataFrame].
        """
        shuffled = self.df.sample(frac=1, random_state=self.seed).reset_index(drop=True)
        batches  = {}
        start    = 0
        for agent in agents:
            end            = min(start + n_per_agent, len(shuffled))
            batches[agent] = shuffled.iloc[start:end].reset_index(drop=True)
            start          = end
        return batches
