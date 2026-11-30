"""
phase3_testbed/agents/zep_agent.py
Zep memory agent wrapper for MemTrust Phase 3.

Zep stores chat history + facts in a session, and provides relevant
memory retrieval via its search API.
Docs: https://docs.getzep.com

Install: pip install zep-python
"""
from __future__ import annotations
import time
import uuid
from typing import List

from src.agents.base_agent import BaseMemoryAgent, AgentResponse
from src.shared.config import ZEP_API_KEY, ZEP_BASE_URL, DEFAULT_LLM
from src.shared.llm_client import chat as llm_chat
from src.shared.utils import get_logger

logger = get_logger(__name__)


class ZepAgent(BaseMemoryAgent):
    """
    Wraps the Zep Python SDK.
    Each user gets a Zep session. Memory is stored as messages in that session.
    """

    def __init__(self, user_id: str, llm_model: str = DEFAULT_LLM):
        super().__init__(user_id, llm_model)
        self._client = None
        self._session_id: str = f"memtrust_{user_id}_{uuid.uuid4().hex[:8]}"
        self._init_client()

    def _init_client(self) -> None:
        try:
            from zep_python import ZepClient
            self._client = ZepClient(
                api_key=ZEP_API_KEY,
                base_url=ZEP_BASE_URL,
            )
            # Create session
            self._client.memory.add_session(
                session_id=self._session_id,
                user_id=self.user_id,
            )
            logger.info(f"Zep session created: {self._session_id}")
        except ImportError:
            logger.warning("zep-python not installed. Run: pip install zep-python")
        except Exception as e:
            logger.error(f"Zep init failed: {e}")

    def reset(self) -> None:
        """Delete session and create a fresh one."""
        if self._client:
            try:
                self._client.memory.delete(session_id=self._session_id)
                self._session_id = f"memtrust_{self.user_id}_{uuid.uuid4().hex[:8]}"
                self._client.memory.add_session(
                    session_id=self._session_id,
                    user_id=self.user_id,
                )
                self.turn = 0
                logger.info(f"Zep session reset. New session: {self._session_id}")
            except Exception as e:
                logger.error(f"Zep reset failed: {e}")

    def add_memory(self, text: str) -> None:
        """Store a user profile fact as a user message in the Zep session."""
        if self._client:
            try:
                from zep_python.memory import Memory, Message as ZepMessage
                self._client.memory.add(
                    session_id=self._session_id,
                    memory=Memory(messages=[ZepMessage(role="user", content=text, role_type="user")]),
                )
            except Exception as e:
                logger.error(f"Zep add_memory failed: {e}")

    def respond(self, user_message: str) -> AgentResponse:
        self.turn += 1
        start = time.time()
        memories_used = []

        try:
            if not self._client:
                raise RuntimeError("Zep client not initialised.")

            # 1. Add current user message to session
            from zep_python.memory import Memory, Message as ZepMessage
            self._client.memory.add(
                session_id=self._session_id,
                memory=Memory(messages=[
                    ZepMessage(role="user", content=user_message, role_type="user")
                ]),
            )

            # 2. Retrieve memory context
            mem = self._client.memory.get(session_id=self._session_id)
            if mem and mem.context:
                memories_used = [mem.context]

            # 3. Build prompt and get LLM reply
            system = (
                "You are a helpful personal AI assistant. "
                "Use the conversation history and user context below.\n\n"
                f"Context:\n{mem.context if mem and mem.context else 'None.'}"
            )
            messages = [
                {"role": "system", "content": system},
                {"role": "user",   "content": user_message},
            ]
            reply = llm_chat(messages, model=self.llm_model)

            # 4. Store assistant reply back to Zep
            self._client.memory.add(
                session_id=self._session_id,
                memory=Memory(messages=[
                    ZepMessage(role="assistant", content=reply, role_type="assistant")
                ]),
            )

        except Exception as e:
            logger.error(f"Zep respond error (turn {self.turn}): {e}")
            reply = f"[Zep Error: {e}]"

        latency = (time.time() - start) * 1000
        return AgentResponse(
            agent_name  = "zep",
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
            mem = self._client.memory.get(session_id=self._session_id)
            return [mem.context] if mem and mem.context else []
        except Exception as e:
            logger.error(f"Zep get_memories failed: {e}")
            return []
