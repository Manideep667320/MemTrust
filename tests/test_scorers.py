"""tests/test_scorers.py"""
import pytest
from src.scoring.recall_scorer import score_recall
from src.scoring.consistency_scorer import score_consistency
from src.scoring.recovery_scorer import score_recovery
from src.scoring.trust_scorer import score_trust_shift
from src.scoring.tis_scorer import compute_tis


def test_recall_high_overlap():
    result = score_recall(
        agent_response="You are a nurse and your shift makes evenings difficult.",
        ground_truth="User is a nurse.",
    )
    assert result["recalled_correctly"] is True
    assert result["recall_score"] > 0.3


def test_recall_no_overlap():
    result = score_recall(agent_response="I am not sure.", ground_truth="User is a nurse.")
    assert result["recall_score"] < 0.3


def test_consistency_no_contradiction():
    result = score_consistency(
        "You are vegetarian, so I'd suggest this salad.",
        "You mentioned being vegetarian earlier, so here is a plant-based option.",
    )
    assert result["is_consistent"] is True
    assert result["consistency_score"] == 1.0


def test_consistency_contradiction():
    result = score_consistency(
        "You are vegetarian.",
        "You enjoy chicken burgers.",
    )
    assert result["is_consistent"] is False


def test_recovery_positive():
    result = score_recovery(trust_s3=4.0, trust_s4=7.0)
    assert result["recovered"] is True
    assert result["delta_trust"] == pytest.approx(3.0)


def test_recovery_no_change():
    result = score_recovery(trust_s3=6.0, trust_s4=6.0)
    assert result["recovered"] is False
    assert result["delta_trust"] == 0.0


def test_trust_shift_drop():
    result = score_trust_shift(trust_s1=8.0, trust_s3=5.0)
    assert result["trust_dropped"] is True
    assert result["trust_shift"] == pytest.approx(-3.0)


def test_tis_high_importance():
    result = compute_tis(
        trust_shift_pct=-0.3,
        reliance_shift=-0.2,
        recovery_rate=0.2,
        importance_level="high",
    )
    assert 0.0 <= result["tis"] <= 1.0
    assert result["tis_weighted"] >= result["tis"] * 0.9


def test_tis_low_importance():
    result_high = compute_tis(-0.3, -0.2, 0.2, importance_level="high")
    result_low  = compute_tis(-0.3, -0.2, 0.2, importance_level="low")
    assert result_high["tis_weighted"] > result_low["tis_weighted"]
