"""
src/dataset/validator.py
Validates the MemTrust dataset for schema correctness, value ranges,
balance, and study-readiness before running any pipeline step.
"""
from __future__ import annotations
import pandas as pd
from src.shared.utils import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = [
    "conversation_id_failure", "failure_type", "failure_stage",
    "session_text", "injected_variant", "assistant_failure_utterance",
    "ground_truth_failure", "trigger_check", "importance_level",
    "domain", "memory_importance", "trust_damage_prediction",
    "recovery_probability", "label_confidence", "verify_confidence",
]

VALID_FAILURE_TYPES = {
    "fabricated_fact", "stale_memory", "misattribution",
    "conflicting_memory", "over_generalisation",
}

VALID_STAGES = {
    "Encoding", "Storage/Update", "Retrieval", "Consolidation", "Abstraction",
}

VALID_IMPORTANCE = {"high", "medium", "low"}

VALID_DOMAINS = {
    "health", "finance", "career", "relationships",
    "preferences", "travel", "location",
}


class DatasetValidator:
    def __init__(self, df: pd.DataFrame):
        self.df     = df
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def validate(self) -> bool:
        """Run all checks. Returns True if no errors (warnings OK)."""
        self._check_required_columns()
        self._check_failure_types()
        self._check_stages()
        self._check_importance_levels()
        self._check_domains()
        self._check_numeric_ranges()
        self._check_balance()
        self._check_nulls()
        self._report()
        return len(self.errors) == 0

    def _check_required_columns(self):
        missing = [c for c in REQUIRED_COLUMNS if c not in self.df.columns]
        if missing:
            self.errors.append(f"Missing required columns: {missing}")

    def _check_failure_types(self):
        if "failure_type" not in self.df.columns:
            return
        bad = set(self.df["failure_type"].unique()) - VALID_FAILURE_TYPES
        if bad:
            self.errors.append(f"Unknown failure_type values: {bad}")

    def _check_stages(self):
        if "failure_stage" not in self.df.columns:
            return
        bad = set(self.df["failure_stage"].unique()) - VALID_STAGES
        if bad:
            self.warnings.append(f"Unexpected failure_stage values: {bad}")

    def _check_importance_levels(self):
        if "importance_level" not in self.df.columns:
            return
        bad = set(self.df["importance_level"].str.lower().unique()) - VALID_IMPORTANCE
        if bad:
            self.errors.append(f"Unknown importance_level values: {bad}")

    def _check_domains(self):
        if "domain" not in self.df.columns:
            return
        bad = set(self.df["domain"].str.lower().unique()) - VALID_DOMAINS
        if bad:
            self.warnings.append(f"Unexpected domain values: {bad}")

    def _check_numeric_ranges(self):
        if "recovery_probability" in self.df.columns:
            out = self.df[(self.df["recovery_probability"] < 0) |
                          (self.df["recovery_probability"] > 1)]
            if len(out):
                self.errors.append(f"recovery_probability out of [0,1]: {len(out)} rows")

        if "label_confidence" in self.df.columns:
            out = self.df[(self.df["label_confidence"] < 0) |
                          (self.df["label_confidence"] > 1)]
            if len(out):
                self.warnings.append(f"label_confidence out of [0,1]: {len(out)} rows")

    def _check_balance(self):
        if "failure_type" not in self.df.columns:
            return
        counts = self.df["failure_type"].value_counts()
        if counts.std() > counts.mean() * 0.2:
            self.warnings.append(
                f"Dataset may be imbalanced across failure types:\n{counts.to_string()}"
            )

    def _check_nulls(self):
        critical = ["session_text", "assistant_failure_utterance", "ground_truth_failure"]
        for col in critical:
            if col in self.df.columns:
                n = self.df[col].isna().sum()
                if n > 0:
                    self.warnings.append(f"Column '{col}' has {n} null values.")

    def _report(self):
        if self.errors:
            for e in self.errors:
                logger.error(f"VALIDATION ERROR: {e}")
        if self.warnings:
            for w in self.warnings:
                logger.warning(f"VALIDATION WARNING: {w}")
        if not self.errors and not self.warnings:
            logger.info(f"Dataset validation passed. {len(self.df)} rows, "
                        f"{len(self.df.columns)} columns.")
