"""
src/human_study/participant_manager.py
Manages participant registration, assignment to failure type (between-subjects),
and session progress tracking.
"""
from __future__ import annotations
import json
import random
from pathlib import Path
from datetime import datetime
from src.shared.config import OUTPUT_DIR
from src.shared.utils import get_logger

logger = get_logger(__name__)

FAILURE_TYPES = [
    "fabricated_fact", "stale_memory", "misattribution",
    "conflicting_memory", "over_generalisation",
]

PARTICIPANTS_FILE = OUTPUT_DIR / "participants.json"


class ParticipantManager:
    """
    Assigns participants to one failure type (between-subjects design).
    Tracks session progress and completion status.
    """

    def __init__(self):
        self._data: dict = self._load()

    def _load(self) -> dict:
        if PARTICIPANTS_FILE.exists():
            with open(PARTICIPANTS_FILE) as f:
                return json.load(f)
        return {}

    def _save(self) -> None:
        PARTICIPANTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(PARTICIPANTS_FILE, "w") as f:
            json.dump(self._data, f, indent=2)

    def register(self, participant_id: str) -> dict:
        """Register a new participant and assign them a failure type."""
        if participant_id in self._data:
            return self._data[participant_id]

        # Balance assignment: pick least-assigned failure type
        counts = {ft: 0 for ft in FAILURE_TYPES}
        for p in self._data.values():
            ft = p.get("failure_type")
            if ft in counts:
                counts[ft] += 1
        assigned_ft = min(counts, key=counts.get)

        record = {
            "participant_id": participant_id,
            "failure_type":   assigned_ft,
            "registered_at":  datetime.now().isoformat(),
            "sessions_done":  [],
            "completed":      False,
        }
        self._data[participant_id] = record
        self._save()
        logger.info(f"Participant {participant_id} assigned to: {assigned_ft}")
        return record

    def get(self, participant_id: str) -> dict | None:
        return self._data.get(participant_id)

    def mark_session_done(self, participant_id: str, session: str) -> None:
        if participant_id in self._data:
            done = self._data[participant_id].setdefault("sessions_done", [])
            if session not in done:
                done.append(session)
            if set(done) >= {"S1", "S2", "S3"}:
                self._data[participant_id]["completed"] = True
            self._save()

    def get_failure_type(self, participant_id: str) -> str:
        record = self.get(participant_id)
        return record["failure_type"] if record else random.choice(FAILURE_TYPES)
