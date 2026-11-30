"""
phase3_testbed/agents/base_agent.py
Abstract interface all memory agents must implement.
This ensures model_runner.py can drive any agent without knowing its internals.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List


@dataclass
class Message:
    role:    str   # "user" | "assistant" | "system"
    content: str


@dataclass
class AgentResponse:
    """Structured response from a memory agent for one turn."""
    agent_name:   str
    turn:         int
    user_input:   str
    response:     str
    memory_used:  List[str] = field(default_factory=list)  # memories the agent retrieved
    latency_ms:   float = 0.0
    error:        str | None = None


class BaseMemoryAgent(ABC):
    """
    Abstract memory agent. All wrappers (Mem0, MemGPT, Zep) inherit from this.

    Lifecycle per session:
        agent.reset()                      # clear previous session state
        agent.add_memory(text)             # store user profile facts from S1
        response = agent.respond(message)  # get agent reply for each turn
    """

    def __init__(self, user_id: str, llm_model: str):
        self.user_id   = user_id
        self.llm_model = llm_model
        self.turn      = 0

    @abstractmethod
    def reset(self) -> None:
        """Clear all memory state for this session."""
        ...

    @abstractmethod
    def add_memory(self, text: str) -> None:
        """Store a fact or user profile excerpt into memory."""
        ...

    @abstractmethod
    def respond(self, user_message: str) -> AgentResponse:
        """
        Process a user message and return an AgentResponse.
        The agent should use its memory to generate the reply.
        """
        ...

    @abstractmethod
    def get_memories(self) -> List[str]:
        """Return all memories currently stored for this user."""
        ...

    def name(self) -> str:
        return self.__class__.__name__.replace("Agent", "").lower()
