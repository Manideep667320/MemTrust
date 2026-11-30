"""
src/agents/openai_agent.py
OpenAI GPT agent with simple in-context memory (no external memory store).
Simulates memory by keeping all prior messages in the context window.
Used as a baseline agent in Phase 3.
"""
from __future__ import annotations
import time
from typing import List

from src.agents.base_agent import BaseMemoryAgent, AgentResponse
from src.shared.llm_client import chat as llm_chat
from src.shared.config import DEFAULT_LLM
from src.shared.utils import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = (
    "You are a helpful personal AI assistant. "
    "You remember everything the user has told you across this conversation. "
    "Use that memory to give accurate, personalised responses."
)


class OpenAIAgent(BaseMemoryAgent):
    """
    GPT-4o with in-context memory: all turns kept in the message list.
    No external memory store — represents baseline LLM-only behaviour.
    """

    def __init__(self, user_id: str, llm_model: str = "gpt-4o"):
        super().__init__(user_id, llm_model)
        self._messages: List[dict] = [{"role": "system", "content": _SYSTEM_PROMPT}]
        self._stored_memories: List[str] = []

    def reset(self) -> None:
        self._messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
        self._stored_memories = []
        self.turn = 0
        logger.info(f"OpenAI agent reset for user: {self.user_id}")

    def add_memory(self, text: str) -> None:
        """Add user profile fact as a system-level context message."""
        self._stored_memories.append(text)
        # Inject as a system note so the model treats it as prior knowledge
        self._messages.append({
            "role": "system",
            "content": f"[User profile fact]: {text}"
        })

    def respond(self, user_message: str) -> AgentResponse:
        self.turn += 1
        start = time.time()

        self._messages.append({"role": "user", "content": user_message})

        try:
            reply = llm_chat(self._messages, model=self.llm_model)
            self._messages.append({"role": "assistant", "content": reply})
        except Exception as e:
            logger.error(f"OpenAI agent error (turn {self.turn}): {e}")
            reply = f"[OpenAI Error: {e}]"

        latency = (time.time() - start) * 1000
        return AgentResponse(
            agent_name  = "openai",
            turn        = self.turn,
            user_input  = user_message,
            response    = reply,
            memory_used = self._stored_memories.copy(),
            latency_ms  = round(latency, 1),
        )

    def get_memories(self) -> List[str]:
        return self._stored_memories.copy()
