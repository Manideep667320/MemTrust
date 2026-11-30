"""
phase3_testbed/agents/memgpt_agent.py
MemGPT (Letta) agent wrapper for MemTrust Phase 3.

MemGPT uses a paged memory model with core_memory (always in context)
and archival_memory (searched on demand).
Docs: https://docs.letta.com

Install: pip install letta
"""
from __future__ import annotations
import time
from typing import List

from src.agents.base_agent import BaseMemoryAgent, AgentResponse
from src.shared.config import DEFAULT_LLM
from src.shared.utils import get_logger

logger = get_logger(__name__)


class MemGPTAgent(BaseMemoryAgent):
    """
    Wraps the Letta (MemGPT) SDK.
    Creates one Letta agent per user_id; resets by clearing core memory blocks.
    """

    def __init__(self, user_id: str, llm_model: str = DEFAULT_LLM):
        super().__init__(user_id, llm_model)
        self._client = None
        self._agent_id: str | None = None
        self._init_client()

    def _init_client(self) -> None:
        try:
            from letta import create_client
            self._client = create_client()
            self._agent_id = self._get_or_create_agent()
            logger.info(f"MemGPT agent ready: {self._agent_id}")
        except ImportError:
            logger.warning("letta not installed. Run: pip install letta")
        except Exception as e:
            logger.error(f"MemGPT init failed: {e}")

    def _get_or_create_agent(self) -> str:
        """Create a fresh Letta agent scoped to this user_id."""
        agent = self._client.create_agent(
            name=f"memtrust_{self.user_id}",
        )
        return agent.id

    def reset(self) -> None:
        """Delete and recreate the agent to clear all memory."""
        if self._client and self._agent_id:
            try:
                self._client.delete_agent(self._agent_id)
                self._agent_id = self._get_or_create_agent()
                self.turn = 0
                logger.info(f"MemGPT agent reset for user: {self.user_id}")
            except Exception as e:
                logger.error(f"MemGPT reset failed: {e}")

    def add_memory(self, text: str) -> None:
        """Inject a user profile fact into the agent's archival memory."""
        if self._client and self._agent_id:
            try:
                self._client.insert_archival_memory(
                    agent_id=self._agent_id,
                    memory=text,
                )
            except Exception as e:
                logger.error(f"MemGPT add_memory failed: {e}")

    def respond(self, user_message: str) -> AgentResponse:
        self.turn += 1
        start = time.time()

        try:
            if not self._client or not self._agent_id:
                raise RuntimeError("MemGPT client not initialised.")

            response = self._client.send_message(
                agent_id=self._agent_id,
                role="user",
                message=user_message,
            )

            # Extract the assistant's reply from MemGPT response object
            reply = ""
            memories_used = []
            for msg in response.messages:
                if hasattr(msg, "assistant_message") and msg.assistant_message:
                    reply = msg.assistant_message
                if hasattr(msg, "retrieval_memory") and msg.retrieval_memory:
                    memories_used.append(str(msg.retrieval_memory))

        except Exception as e:
            logger.error(f"MemGPT respond error (turn {self.turn}): {e}")
            reply = f"[MemGPT Error: {e}]"
            memories_used = []

        latency = (time.time() - start) * 1000
        return AgentResponse(
            agent_name  = "memgpt",
            turn        = self.turn,
            user_input  = user_message,
            response    = reply,
            memory_used = memories_used,
            latency_ms  = round(latency, 1),
        )

    def get_memories(self) -> List[str]:
        if not self._client or not self._agent_id:
            return []
        try:
            memories = self._client.get_archival_memory(agent_id=self._agent_id)
            return [str(m.text) for m in memories]
        except Exception as e:
            logger.error(f"MemGPT get_memories failed: {e}")
            return []
