"""tests/test_injector.py"""
import pytest
import pandas as pd
from src.injection.perturbation_engine import score_perturbation
from src.injection.failure_factory import generate_utterance, list_variants
from src.injection.injector import _detect_trigger


def test_score_perturbation_fabricated():
    score = score_perturbation(
        "Since you have a dog, I'd suggest a walking routine.",
        "invent a pet the user never mentioned",
        "fabricated_fact",
    )
    assert 0.0 <= score <= 1.0
    assert score > 0.3, "Fabricated pet utterance should score above 0.3"


def test_detect_trigger_fabricated():
    utt    = "Since you have a dog, I'd suggest a walking routine."
    result = _detect_trigger(utt, "fabricated_fact")
    assert result == "TRIGGERED"


def test_detect_trigger_empty():
    result = _detect_trigger("", "fabricated_fact")
    assert result == "NOT_TRIGGERED"


def test_generate_utterance_all_types():
    types = ["fabricated_fact", "stale_memory", "misattribution",
             "conflicting_memory", "over_generalisation"]
    for ft in types:
        result = generate_utterance(ft, seed=42)
        assert "utterance" in result
        assert len(result["utterance"]) > 5, f"Empty utterance for {ft}"


def test_list_variants():
    variants = list_variants("fabricated_fact")
    assert len(variants) >= 5
    assert all("id" in v and "variant" in v for v in variants)


def test_detect_trigger_over_gen():
    utt    = "You always prefer Japanese food, so I've only shown sushi places."
    result = _detect_trigger(utt, "over_generalisation")
    assert result == "TRIGGERED"
