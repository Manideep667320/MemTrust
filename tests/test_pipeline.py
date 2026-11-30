"""tests/test_pipeline.py — integration test for the full pipeline (mocked LLM)."""
import pytest
import pandas as pd
from unittest.mock import patch
from src.testbed.conversation_runner import run_conversation
from src.agents.openai_agent import OpenAIAgent
from src.dataset.validator import DatasetValidator


SAMPLE_ROW = {
    "conversation_id_failure":      "TEST-001",
    "failure_type":                  "fabricated_fact",
    "failure_stage":                 "Encoding",
    "session_text":                  "[S1 user profile] I am a software engineer. I live in Hyderabad. [S-exposure user] Can you suggest something?",
    "assistant_failure_utterance":   "Since you have a dog, I'd suggest a walking routine.",
    "ground_truth_failure":          "User never mentioned a pet.",
    "injected_variant":              "invent a pet the user never mentioned",
    "importance_level":              "high",
    "domain":                        "preferences",
    "trigger_check":                 "TRIGGERED",
    "study_ready":                   True,
    "verified":                      True,
    "check_structural":              True,
    "check_signal":                  True,
    "check_counterfact":             True,
    "memory_importance":             "high",
    "trust_damage_prediction":       9,
    "recovery_probability":          0.35,
    "label_confidence":              0.9,
    "verify_confidence":             0.9,
    "severity_hyp":                  "Very High",
    "flagged_turn":                  "S-exposure",
    "label_final":                   "fabricated_fact",
}


@patch("src.agents.openai_agent.llm_chat", return_value="Here is a helpful response.")
def test_full_conversation_run(mock_chat):
    agent  = OpenAIAgent(user_id="test_user_001")
    result = run_conversation(agent, SAMPLE_ROW)
    assert result.conversation_id == "TEST-001"
    assert result.s1_facts_loaded >= 1
    assert result.s2_response == "Here is a helpful response."
    assert result.error is None


def test_validator_passes_sample_row():
    df        = pd.DataFrame([SAMPLE_ROW])
    validator = DatasetValidator(df)
    # Should not raise; may have warnings but no errors
    passed = validator.validate()
    assert passed or len(validator.errors) == 0
