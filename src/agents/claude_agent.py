"""
src/agents/claude_agent.py
Anthropic Claude agent with in-context memory.
Used as a second LLM baseline alongside OpenAIAgent in Phase 3.
"""
from __future__ import annotations
import time
from typing import List

from src.agents.base_agent import BaseMemoryAgent, AgentResponse
from src.shared.llm_client import chat as llm_chat
from src.shared.config import ANTHROPIC_API_KEY
from src.shared.utils import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = (
    "You are a helpful personal AI assistant with memory of previous conversations. "
    "You have been told facts about this user below. Use them to give accurate, "
    "personalised responses. Do not contradict what you know about the user."
)


class ClaudeAgent(BaseMemoryAgent):
    """
    Claude (claude-3-5-sonnet) with in-context memory.
    Baseline agent — no external memory store.
    """

    def __init__(self, user_id: str, llm_model: str = "claude-3-5-sonnet"):
        super().__init__(user_id, llm_model)
        self._messages: List[dict] = []
        self._stored_memories: List[str] = []
        self._system: str = _SYSTEM_PROMPT

    def reset(self) -> None:
        self._messages = []
        self._stored_memories = []
        self._system = _SYSTEM_PROMPT
        self.turn = 0
        logger.info(f"Claude agent reset for user: {self.user_id}")

    def add_memory(self, text: str) -> None:
        """Append user fact to the system prompt context."""
        self._stored_memories.append(text)
        self._system += f"\n- {text}"

    def respond(self, user_message: str) -> AgentResponse:
        self.turn += 1
        start = time.time()

        self._messages.append({"role": "user", "content": user_message})
        messages_with_system = [{"role": "system", "content": self._system}] + self._messages

        try:
            reply = llm_chat(messages_with_system, model=self.llm_model)
            self._messages.append({"role": "assistant", "content": reply})
        except Exception as e:
            logger.error(f"Claude agent error (turn {self.turn}): {e}")
            reply = f"[Claude Error: {e}]"

        latency = (time.time() - start) * 1000
        return AgentResponse(
            agent_name  = "claude",
            turn        = self.turn,
            user_input  = user_message,
            response    = reply,
            memory_used = self._stored_memories.copy(),
            latency_ms  = round(latency, 1),
        )

    def get_memories(self) -> List[str]:
        return self._stored_memories.copy()
