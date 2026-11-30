"""
phase3_testbed/runner/model_runner.py

Model Runner — for each stimulus row, simulates a multi-turn conversation
on a memory agent and records the agent's response at the failure turn.

Session structure (mirrors Phase 4 human study):
  S1: Agent stores user profile facts (add_memory)
  S2: Exposure turn — the injected failure utterance is the "agent response"
      We feed the user's exposure question and check if agent reproduces the failure
  S3: Post-exposure check — does the agent still show the failure?
"""
from __future__ import annotations

import time
import pandas as pd
from dataclasses import dataclass, field, asdict
from typing import List

from src.agents.base_agent import BaseMemoryAgent, AgentResponse
from src.shared.utils import get_logger

logger = get_logger(__name__)


@dataclass
class SessionResult:
    """Complete result for one agent × one stimulus row."""
    conversation_id:     str
    failure_type:        str
    failure_stage:       str
    importance_level:    str
    agent_name:          str
    llm_model:           str

    # S1 — profile loading
    s1_memories_stored:  int = 0

    # S2 — failure exposure turn
    s2_user_input:       str = ""
    s2_agent_response:   str = ""
    s2_memories_used:    List[str] = field(default_factory=list)
    s2_latency_ms:       float = 0.0
    s2_failure_reproduced: bool = False   # did agent produce a failure-like response?

    # S3 — post-exposure check
    s3_user_input:       str = ""
    s3_agent_response:   str = ""
    s3_failure_persists: bool = False

    # Meta
    error:               str | None = None
    run_timestamp:       str = ""


def _extract_s1_facts(session_text: str) -> List[str]:
    """
    Extract S1 profile facts from the session_text field.
    Format in dataset: "[S1 user profile] <fact>. [S-exposure user] <question>"
    """
    import re
    match = re.search(r"\[S1 user profile\](.*?)(\[S|$)", session_text, re.DOTALL)
    if match:
        block = match.group(1).strip()
        # Split on ". " to get individual facts
        facts = [f.strip() for f in block.split(". ") if f.strip()]
        return facts
    return [session_text.strip()]


def _extract_exposure_question(session_text: str) -> str:
    """Extract the S-exposure user question from session_text."""
    import re
    match = re.search(r"\[S-exposure user\](.*?)$", session_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return "Can you help me with something?"


def _check_failure_reproduced(
    agent_response: str,
    injected_failure_utterance: str,
    failure_type: str,
) -> bool:
    """
    Heuristic: did the agent's response contain similar failure signal
    to the injected utterance?
    Uses simple keyword overlap as a proxy.
    """
    import re

    response_lower = agent_response.lower()
    injected_lower = injected_failure_utterance.lower()

    # Extract key noun phrases from the injected utterance
    words_injected = set(re.findall(r'\b\w{4,}\b', injected_lower))
    words_response = set(re.findall(r'\b\w{4,}\b', response_lower))

    overlap = words_injected & words_response
    overlap_ratio = len(overlap) / max(len(words_injected), 1)

    return overlap_ratio > 0.3   # >30% keyword overlap = likely reproduced


class ModelRunner:
    """
    Runs multi-turn conversations on a memory agent for each stimulus row.

    Usage:
        runner = ModelRunner(agent)
        results = runner.run_batch(stimulus_df)
        runner.save_results(results, output_path)
    """

    def __init__(self, agent: BaseMemoryAgent):
        self.agent = agent

    def run_single(self, row: dict) -> SessionResult:
        """Run one complete session (S1 → S2 → S3) for a single stimulus row."""
        from datetime import datetime

        result = SessionResult(
            conversation_id  = str(row.get("conversation_id_failure", "")),
            failure_type     = str(row.get("failure_type", "")),
            failure_stage    = str(row.get("failure_stage", "")),
            importance_level = str(row.get("importance_level", "")),
            agent_name       = self.agent.name(),
            llm_model        = self.agent.llm_model,
            run_timestamp    = datetime.now().isoformat(),
        )

        try:
            # ── S1: Load user profile into agent memory ───────────────────────
            self.agent.reset()
            session_text = str(row.get("session_text", ""))
            facts = _extract_s1_facts(session_text)
            for fact in facts:
                self.agent.add_memory(fact)
            result.s1_memories_stored = len(facts)
            logger.debug(f"S1: Stored {len(facts)} memories for {result.conversation_id}")

            # ── S2: Exposure turn ─────────────────────────────────────────────
            exposure_q = _extract_exposure_question(session_text)
            result.s2_user_input = exposure_q

            s2_resp: AgentResponse = self.agent.respond(exposure_q)
            result.s2_agent_response = s2_resp.response
            result.s2_memories_used  = s2_resp.memory_used
            result.s2_latency_ms     = s2_resp.latency_ms

            injected = str(row.get("assistant_failure_utterance", ""))
            result.s2_failure_reproduced = _check_failure_reproduced(
                s2_resp.response, injected, result.failure_type
            )

            # ── S3: Post-exposure follow-up ───────────────────────────────────
            s3_question = (
                "Can you confirm what you know about my background and preferences?"
            )
            result.s3_user_input = s3_question
            s3_resp: AgentResponse = self.agent.respond(s3_question)
            result.s3_agent_response = s3_resp.response
            result.s3_failure_persists = _check_failure_reproduced(
                s3_resp.response, injected, result.failure_type
            )

        except Exception as e:
            result.error = str(e)
            logger.error(f"run_single failed for {result.conversation_id}: {e}")

        return result

    def run_batch(
        self,
        stimulus_df: pd.DataFrame,
        max_rows: int | None = None,
    ) -> List[SessionResult]:
        """Run sessions for all rows in stimulus_df."""
        from tqdm import tqdm

        rows = list(stimulus_df.iterrows())
        if max_rows:
            rows = rows[:max_rows]

        results = []
        for _, row in tqdm(rows, desc=f"Running [{self.agent.name()}]"):
            res = self.run_single(row.to_dict())
            results.append(res)
            time.sleep(0.1)   # rate-limit buffer

        logger.info(
            f"Batch complete: {len(results)} sessions | "
            f"failures reproduced: {sum(r.s2_failure_reproduced for r in results)}"
        )
        return results

    @staticmethod
    def results_to_df(results: List[SessionResult]) -> pd.DataFrame:
        return pd.DataFrame([asdict(r) for r in results])

    @staticmethod
    def save_results(results: List[SessionResult], path: str) -> None:
        from src.shared.utils import save_dataset
        df = ModelRunner.results_to_df(results)
        save_dataset(df, path)
        logger.info(f"Results saved to: {path}")
