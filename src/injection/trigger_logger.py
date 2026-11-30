"""
phase2_injection/injection/trigger_logger.py
Logs trigger check outcomes per row to a JSONL run log for audit trail.
"""
from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime
from src.shared.config import OUTPUT_DIR


class TriggerLogger:
    """
    Append-only JSONL logger for trigger check events.
    One JSON record per row, written during injection.

    Usage:
        logger = TriggerLogger()
        logger.log(row_id="FABR-001", failure_type="fabricated_fact",
                   trigger="TRIGGERED", score=0.85)
        logger.close()
    """

    def __init__(self, run_id: str | None = None):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_id = run_id or ts
        self.path = OUTPUT_DIR / f"trigger_log_{self.run_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "w", encoding="utf-8")
        self._count = {"TRIGGERED": 0, "NOT_TRIGGERED": 0, "AMBIGUOUS": 0}

    def log(
        self,
        row_id: str,
        failure_type: str,
        trigger: str,
        score: float,
        notes: str = "",
    ) -> None:
        record = {
            "run_id":       self.run_id,
            "timestamp":    datetime.now().isoformat(),
            "row_id":       row_id,
            "failure_type": failure_type,
            "trigger":      trigger,
            "pert_score":   score,
            "notes":        notes,
        }
        self._file.write(json.dumps(record) + "\n")
        self._count[trigger] = self._count.get(trigger, 0) + 1

    def summary(self) -> dict:
        return {
            "run_id": self.run_id,
            "total":  sum(self._count.values()),
            "counts": self._count,
        }

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
