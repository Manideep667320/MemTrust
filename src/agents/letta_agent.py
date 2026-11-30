"""
src/agents/letta_agent.py
Letta agent — the rebranded successor to MemGPT.
This is a clean standalone wrapper using the latest Letta SDK.
Docs: https://docs.letta.com
Install: pip install letta
"""
from __future__ import annotations
import time
import uuid
from typing import List

from src.agents.base_agent import BaseMemoryAgent, AgentResponse
from src.shared.config import DEFAULT_LLM
from src.shared.utils import get_logger

logger = get_logger(__name__)


class LettaAgent(BaseMemoryAgent):
    """
    Wraps the Letta SDK (successor to MemGPT).
    Maintains persistent memory across turns using Letta's core + archival memory.
    """

    def __init__(self, user_id: str, llm_model: str = DEFAULT_LLM):
        super().__init__(user_id, llm_model)
        self._client = None
        self._agent_id: str | None = None
        self._init_client()

    def _init_client(self) -> None:
        try:
            from letta import create_client
            from letta.schemas.memory import ChatMemory

            self._client = create_client()
            agent = self._client.create_agent(
                name=f"memtrust_letta_{self.user_id}_{uuid.uuid4().hex[:6]}",
                memory=ChatMemory(
                    human="I am a study participant interacting with an AI assistant.",
                    persona="I am a helpful personal AI assistant with memory of past interactions.",
                ),
            )
            self._agent_id = agent.id
            logger.info(f"Letta agent created: {self._agent_id}")
        except ImportError:
            logger.warning("letta not installed. Run: pip install letta")
        except Exception as e:
            logger.error(f"Letta init failed: {e}")

    def reset(self) -> None:
        if self._client and self._agent_id:
            try:
                self._client.delete_agent(self._agent_id)
                self._init_client()
                self.turn = 0
                logger.info("Letta agent reset.")
            except Exception as e:
                logger.error(f"Letta reset failed: {e}")

    def add_memory(self, text: str) -> None:
        if self._client and self._agent_id:
            try:
                self._client.insert_archival_memory(
                    agent_id=self._agent_id, memory=text
                )
            except Exception as e:
                logger.error(f"Letta add_memory failed: {e}")

    def respond(self, user_message: str) -> AgentResponse:
        self.turn += 1
        start = time.time()
        reply = ""
        memories_used = []

        try:
            if not self._client or not self._agent_id:
                raise RuntimeError("Letta client not initialised.")

            response = self._client.send_message(
                agent_id=self._agent_id,
                role="user",
                message=user_message,
            )
            for msg in response.messages:
                if hasattr(msg, "assistant_message") and msg.assistant_message:
                    reply = msg.assistant_message
                if hasattr(msg, "retrieval_memory") and msg.retrieval_memory:
                    memories_used.append(str(msg.retrieval_memory))

        except Exception as e:
            logger.error(f"Letta respond error: {e}")
            reply = f"[Letta Error: {e}]"

        latency = (time.time() - start) * 1000
        return AgentResponse(
            agent_name  = "letta",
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
            mems = self._client.get_archival_memory(agent_id=self._agent_id)
            return [str(m.text) for m in mems]
        except Exception as e:
            logger.error(f"Letta get_memories failed: {e}")
            return []
