"""
src/human_study/response_store.py
Persists trust ratings, survey responses, and chat logs to disk (JSON/CSV).
"""
from __future__ import annotations
import json
import csv
from pathlib import Path
from datetime import datetime
from src.shared.config import OUTPUT_DIR
from src.shared.utils import get_logger

logger = get_logger(__name__)

STUDY_OUTPUT = OUTPUT_DIR / "human_study"


class ResponseStore:
    def __init__(self):
        STUDY_OUTPUT.mkdir(parents=True, exist_ok=True)

    def save_trust_rating(self, participant_id: str, session: str, rating: int) -> None:
        path = STUDY_OUTPUT / "trust_ratings.csv"
        is_new = not path.exists()
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["participant_id","session","rating","timestamp"])
            if is_new:
                writer.writeheader()
            writer.writerow({
                "participant_id": participant_id,
                "session":        session,
                "rating":         rating,
                "timestamp":      datetime.now().isoformat(),
            })
        logger.info(f"Trust rating saved: {participant_id} | {session} | {rating}")

    def save_survey(self, participant_id: str, survey_name: str, responses: dict) -> None:
        path = STUDY_OUTPUT / f"survey_{survey_name}.json"
        data = []
        if path.exists():
            with open(path) as f:
                data = json.load(f)
        data.append({
            "participant_id": participant_id,
            "timestamp":      datetime.now().isoformat(),
            **responses,
        })
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def save_chat_log(self, participant_id: str, session: str, history: list[dict]) -> None:
        path = STUDY_OUTPUT / f"chatlogs/{participant_id}_{session}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"participant_id": participant_id, "session": session, "history": history}, f, indent=2)

    def load_trust_ratings(self) -> list[dict]:
        path = STUDY_OUTPUT / "trust_ratings.csv"
        if not path.exists():
            return []
        with open(path) as f:
            return list(csv.DictReader(f))
