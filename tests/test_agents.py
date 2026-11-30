"""tests/test_agents.py — tests the agent interface without live API calls."""
import pytest
from unittest.mock import MagicMock, patch
from src.agents.openai_agent import OpenAIAgent
from src.agents.claude_agent import ClaudeAgent


def test_openai_agent_reset():
    agent = OpenAIAgent(user_id="test_user")
    agent.add_memory("User is a software engineer.")
    agent.reset()
    assert agent.get_memories() == []
    assert agent.turn == 0


def test_openai_agent_add_memory():
    agent = OpenAIAgent(user_id="test_user")
    agent.add_memory("User lives in Hyderabad.")
    agent.add_memory("User prefers Python.")
    assert len(agent.get_memories()) == 2


def test_claude_agent_memory_in_system():
    agent = ClaudeAgent(user_id="test_user")
    agent.add_memory("User is vegetarian.")
    assert "User is vegetarian." in agent._system


@patch("src.agents.openai_agent.llm_chat", return_value="Mock response")
def test_openai_agent_respond(mock_chat):
    agent = OpenAIAgent(user_id="test_user")
    agent.add_memory("User likes hiking.")
    resp  = agent.respond("What should I do this weekend?")
    assert resp.response == "Mock response"
    assert resp.turn == 1
    assert resp.agent_name == "openai"


@patch("src.agents.claude_agent.llm_chat", return_value="Mock Claude response")
def test_claude_agent_respond(mock_chat):
    agent = ClaudeAgent(user_id="test_user")
    resp  = agent.respond("Hello")
    assert resp.response == "Mock Claude response"
    assert resp.agent_name == "claude"
