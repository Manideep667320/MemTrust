"""
shared/utils.py
Common helpers used across Phase 2 and Phase 3.
"""
from __future__ import annotations
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Any

import sys
import os
# Auto-inject user site-packages to sys.path so --user installs are resolvable
user_site = os.path.expandvars(r"%APPDATA%\Python\Python312\site-packages")
if os.path.exists(user_site) and user_site not in sys.path:
    sys.path.insert(0, user_site)

import pandas as pd


# ── Logging ───────────────────────────────────────────────────────────────────

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a logger with a consistent format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                              datefmt="%H:%M:%S")
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ── File I/O ──────────────────────────────────────────────────────────────────

def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load the MemTrust CSV and validate required columns exist."""
    df = pd.read_csv(path)
    required = [
        "conversation_id_failure", "failure_type", "failure_stage",
        "session_text", "injected_variant", "assistant_failure_utterance",
        "ground_truth_failure", "trigger_check", "importance_level",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    return df


def save_dataset(df: pd.DataFrame, path: str | Path) -> None:
    """Save DataFrame to CSV, creating parent dirs as needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_json(data: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path: str | Path) -> Any:
    with open(path) as f:
        return json.load(f)


# ── Timestamp ─────────────────────────────────────────────────────────────────

def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ── DataFrame helpers ─────────────────────────────────────────────────────────

def stratified_sample(
    df: pd.DataFrame,
    n_per_cell: int,
    group_cols: list[str],
    seed: int = 42,
) -> pd.DataFrame:
    """
    Sample n_per_cell rows from each unique combination of group_cols.
    Used by data_loader to build balanced stimulus sets.
    """
    groups = df.groupby(group_cols)
    samples = []
    for _, grp in groups:
        samples.append(grp.sample(min(n_per_cell, len(grp)), random_state=seed))
    return pd.concat(samples).reset_index(drop=True)
