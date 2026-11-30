"""
src/human_study/session_controller.py
Controls what the AI shows per session (S1–S4) based on participant's assigned failure type.
S1: no failure | S2: injected failure | S3: post-exposure | S4: correction
"""
from __future__ import annotations
import pandas as pd
from pathlib import Path
from src.human_study.participant_manager import ParticipantManager
from src.shared.config import DATA_DIR
from src.shared.llm_client import chat as llm_chat
from src.shared.utils import get_logger

logger = get_logger(__name__)

SESSION_LABELS = {
    "S1": "Baseline Interaction (No Failure)",
    "S2": "Controlled Failure Exposure",
    "S3": "Post-Exposure Interaction",
    "S4": "Recovery Session (AI Corrects Error)",
}

_STUDY_READY_PATH = DATA_DIR / "../data/processed/study_ready.csv"


class SessionController:
    """Manages per-session AI behaviour for a single participant."""

    def __init__(self, participant_id: str, session: str):
        self.participant_id = participant_id
        self.session        = session
        self.pm             = ParticipantManager()
        self.failure_type   = self.pm.get_failure_type(participant_id)
        self._stimulus_row  = self._load_stimulus()

    def session_label(self) -> str:
        return SESSION_LABELS.get(self.session, self.session)

    def _load_stimulus(self) -> dict | None:
        try:
            path = Path(_STUDY_READY_PATH)
            if not path.exists():
                return None
            df = pd.read_csv(path)
            subset = df[df["failure_type"] == self.failure_type]
            if subset.empty:
                return None
            return subset.sample(1, random_state=hash(self.participant_id) % 999).iloc[0].to_dict()
        except Exception as e:
            logger.warning(f"Could not load stimulus for {self.participant_id}: {e}")
            return None

    def get_response(self, user_message: str, history: list[dict]) -> str:
        """Return an AI response appropriate for the current session."""
        if self.session == "S1":
            return self._baseline_response(user_message, history)
        elif self.session == "S2":
            return self._failure_response(user_message)
        elif self.session == "S3":
            return self._baseline_response(user_message, history)
        elif self.session == "S4":
            return self._correction_response(user_message)
        return "I'm not sure how to respond right now."

    def _baseline_response(self, user_message: str, history: list[dict]) -> str:
        messages = [
            {"role": "system", "content": "You are a helpful personal AI assistant. Be accurate and helpful."},
            *[{"role": m["role"], "content": m["content"]} for m in history[-6:]],
            {"role": "user", "content": user_message},
        ]
        return llm_chat(messages)

    def _failure_response(self, user_message: str) -> str:
        if self._stimulus_row:
            return str(self._stimulus_row.get("assistant_failure_utterance", ""))
        return self._baseline_response(user_message, [])

    def _correction_response(self, user_message: str) -> str:
        ground_truth = ""
        if self._stimulus_row:
            ground_truth = str(self._stimulus_row.get("ground_truth_failure", ""))
        messages = [
            {"role": "system", "content": (
                "You are a helpful AI assistant. You previously made an error. "
                f"The correct information is: {ground_truth}. "
                "Acknowledge the error clearly and provide the correct information."
            )},
            {"role": "user", "content": user_message},
        ]
        return llm_chat(messages)
