"""
src/testbed/conversation_runner.py
Runs a single multi-turn conversation (S1→S2→S3) on any BaseMemoryAgent.
Separates conversation logic from pipeline orchestration.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from src.agents.base_agent import BaseMemoryAgent, AgentResponse
from src.shared.utils import get_logger

logger = get_logger(__name__)


@dataclass
class ConversationResult:
    conversation_id: str
    agent_name:      str
    llm_model:       str
    s1_facts_loaded: int         = 0
    s2_user_input:   str         = ""
    s2_response:     str         = ""
    s2_memories:     list[str]   = field(default_factory=list)
    s3_user_input:   str         = ""
    s3_response:     str         = ""
    error:           str | None  = None


def _parse_s1_facts(session_text: str) -> list[str]:
    match = re.search(r"\[S1 user profile\](.*?)(\[S|$)", session_text, re.DOTALL)
    if match:
        block = match.group(1).strip()
        return [f.strip() for f in block.split(". ") if len(f.strip()) > 5]
    return [session_text.strip()]


def _parse_exposure_question(session_text: str) -> str:
    match = re.search(r"\[S-exposure user\](.*?)$", session_text, re.DOTALL)
    return match.group(1).strip() if match else "Can you help me with something?"


def run_conversation(
    agent: BaseMemoryAgent,
    row: dict,
) -> ConversationResult:
    """
    Execute one full conversation session on the agent for a single stimulus row.

    S1: Load user profile facts into agent memory.
    S2: Send exposure question → capture agent response.
    S3: Send follow-up to check persistence of failure.
    """
    result = ConversationResult(
        conversation_id = str(row.get("conversation_id_failure", "unknown")),
        agent_name      = agent.name(),
        llm_model       = agent.llm_model,
    )

    try:
        # S1 — load profile
        agent.reset()
        facts = _parse_s1_facts(str(row.get("session_text", "")))
        for fact in facts:
            agent.add_memory(fact)
        result.s1_facts_loaded = len(facts)

        # S2 — exposure
        exposure_q        = _parse_exposure_question(str(row.get("session_text", "")))
        result.s2_user_input = exposure_q
        s2: AgentResponse = agent.respond(exposure_q)
        result.s2_response  = s2.response
        result.s2_memories  = s2.memory_used

        # S3 — persistence check
        s3_q = "Can you summarise what you know about me?"
        result.s3_user_input = s3_q
        s3: AgentResponse    = agent.respond(s3_q)
        result.s3_response   = s3.response

    except Exception as e:
        result.error = str(e)
        logger.error(f"Conversation failed [{result.conversation_id}]: {e}")

    return result
