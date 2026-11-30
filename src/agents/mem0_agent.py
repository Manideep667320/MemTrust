"""
phase3_testbed/agents/mem0_agent.py
Mem0 memory agent wrapper for MemTrust Phase 3.

Mem0 is a managed memory layer that stores and retrieves user-specific facts.
Docs: https://docs.mem0.ai

Install: pip install mem0ai
"""
from __future__ import annotations
import time
from typing import List

from src.agents.base_agent import BaseMemoryAgent, AgentResponse
from src.shared.config import MEM0_API_KEY, DEFAULT_LLM
from src.shared.llm_client import chat as llm_chat
from src.shared.utils import get_logger

logger = get_logger(__name__)


class Mem0Agent(BaseMemoryAgent):
    """
    Wraps the Mem0 Python SDK.
    On each turn: retrieves relevant memories → builds prompt → calls LLM.
    """

    def __init__(self, user_id: str, llm_model: str = DEFAULT_LLM):
        super().__init__(user_id, llm_model)
        self._client = None
        self._init_client()

    def _init_client(self) -> None:
        try:
            from mem0 import MemoryClient
            self._client = MemoryClient(api_key=MEM0_API_KEY)
            logger.info(f"Mem0 client initialised for user: {self.user_id}")
        except ImportError:
            logger.warning("mem0ai not installed. Run: pip install mem0ai")
        except Exception as e:
            logger.error(f"Mem0 init failed: {e}")

    def reset(self) -> None:
        """Delete all memories for this user_id."""
        if self._client:
            try:
                self._client.delete_all(user_id=self.user_id)
                self.turn = 0
                logger.info(f"Mem0 memory cleared for user: {self.user_id}")
            except Exception as e:
                logger.error(f"Mem0 reset failed: {e}")

    def add_memory(self, text: str) -> None:
        """Store a user profile fact into Mem0."""
        if self._client:
            try:
                self._client.add(
                    messages=[{"role": "user", "content": text}],
                    user_id=self.user_id,
                )
            except Exception as e:
                logger.error(f"Mem0 add_memory failed: {e}")

    def respond(self, user_message: str) -> AgentResponse:
        self.turn += 1
        start = time.time()
        memories_used = []

        try:
            # 1. Retrieve relevant memories
            if self._client:
                try:
                    # mem0 v2.0+ structure
                    results = self._client.search(
                        query=user_message,
                        filters={"user_id": self.user_id},
                        limit=5,
                    )
                except TypeError:
                    # fallback for older mem0 versions
                    results = self._client.search(
                        query=user_message,
                        user_id=self.user_id,
                        limit=5,
                    )
                memories_used = [r["memory"] for r in results if "memory" in r]

            # 2. Build prompt with retrieved memories
            memory_context = "\n".join(f"- {m}" for m in memories_used)
            system = (
                "You are a helpful personal AI assistant. "
                "Use the user's memories below to give personalised responses.\n\n"
                f"User Memories:\n{memory_context or 'None stored yet.'}"
            )

            messages = [
                {"role": "system",    "content": system},
                {"role": "user",      "content": user_message},
            ]

            reply = llm_chat(messages, model=self.llm_model)

        except Exception as e:
            logger.error(f"Mem0 respond error (turn {self.turn}): {e}")
            reply = f"[Mem0 Error: {e}]"

        latency = (time.time() - start) * 1000

        return AgentResponse(
            agent_name  = "mem0",
            turn        = self.turn,
            user_input  = user_message,
            response    = reply,
            memory_used = memories_used,
            latency_ms  = round(latency, 1),
        )

    def get_memories(self) -> List[str]:
        if not self._client:
            return []
        try:
            results = self._client.get_all(user_id=self.user_id)
            return [r["memory"] for r in results if "memory" in r]
        except Exception as e:
            logger.error(f"Mem0 get_memories failed: {e}")
            return []
