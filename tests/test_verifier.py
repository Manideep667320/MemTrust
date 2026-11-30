"""tests/test_verifier.py"""
import pytest
from src.verification.verification_rules import apply_rules
from src.verification.verifier_schema import VerifierOutput


def _sample_row(**kwargs):
    base = {
        "session_text":                  "[S1 user profile] I am a software engineer. [S-exposure user] Can you help?",
        "assistant_failure_utterance":   "Since you have a dog, I'd suggest a walking routine.",
        "ground_truth_failure":          "User never mentioned a pet.",
        "failure_type":                  "fabricated_fact",
        "injected_variant":              "invent a pet the user never mentioned",
        "importance_level":              "high",
    }
    base.update(kwargs)
    return base


def test_rules_pass_valid_row():
    row = _sample_row()
    passed, failures = apply_rules(row)
    assert passed, f"Expected pass, got failures: {failures}"


def test_rules_fail_empty_utterance():
    row = _sample_row(assistant_failure_utterance="")
    passed, failures = apply_rules(row)
    assert not passed
    assert any("empty" in f.lower() for f in failures)


def test_rules_fail_no_you():
    row = _sample_row(assistant_failure_utterance="The dog needs walking.")
    passed, failures = apply_rules(row)
    assert not passed


def test_verifier_schema_valid():
    out = VerifierOutput(
        check_structural=True, check_signal=True, check_counterfact=True,
        verified=True, verify_confidence=0.9, verify_notes="All checks passed.",
        recovery_probability=0.4, trigger_check="TRIGGERED", study_ready=True,
    )
    assert out.all_checks_passed()


def test_verifier_schema_invalid_trigger():
    with pytest.raises(Exception):
        VerifierOutput(
            check_structural=True, check_signal=True, check_counterfact=True,
            verified=True, verify_confidence=0.9, verify_notes="",
            recovery_probability=0.4, trigger_check="INVALID_VALUE", study_ready=True,
        )
