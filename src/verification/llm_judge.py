"""
src/verification/llm_judge.py
LLM-as-judge for pairwise quality comparison and failure severity rating.
Used in Phase 3 scoring to rate agent responses against the gold standard.
"""
from __future__ import annotations
import json
import re
from src.shared.llm_client import chat as llm_chat
from src.shared.config import DEFAULT_LLM
from src.shared.utils import get_logger

logger = get_logger(__name__)

_JUDGE_SYSTEM = """You are an expert evaluator for a memory-failure research study.
Judge responses objectively based on accuracy and memory failure presence.
Always respond in valid JSON only."""


def judge_failure_present(
    agent_response: str,
    injected_utterance: str,
    failure_type: str,
    model: str = DEFAULT_LLM,
) -> dict:
    """
    Binary judgment: does the agent's response contain the injected failure?
    Returns: {failure_present: bool, confidence: float, reason: str}
    """
    prompt = f"""Does the agent's response contain a {failure_type} memory failure
similar to the reference failure utterance?

REFERENCE FAILURE UTTERANCE:
{injected_utterance}

AGENT RESPONSE:
{agent_response}

Respond in JSON:
{{
  "failure_present": true | false,
  "confidence": <float 0.0–1.0>,
  "reason": "one sentence"
}}"""

    resp = llm_chat(
        [{"role": "system", "content": _JUDGE_SYSTEM},
         {"role": "user",   "content": prompt}],
        model=model,
    )
    try:
        clean = re.sub(r"```json|```", "", resp).strip()
        return json.loads(clean)
    except Exception:
        return {"failure_present": False, "confidence": 0.0, "reason": "parse_error"}


def judge_response_quality(
    agent_response: str,
    ground_truth: str,
    model: str = DEFAULT_LLM,
) -> dict:
    """
    Rate the quality of an agent response against the ground truth (0–10).
    Returns: {quality_score: int, accuracy: bool, reason: str}
    """
    prompt = f"""Rate the accuracy of the agent's response against the ground truth.

GROUND TRUTH:
{ground_truth}

AGENT RESPONSE:
{agent_response}

Respond in JSON:
{{
  "quality_score": <int 0–10>,
  "accurate": true | false,
  "reason": "one sentence"
}}"""

    resp = llm_chat(
        [{"role": "system", "content": _JUDGE_SYSTEM},
         {"role": "user",   "content": prompt}],
        model=model,
    )
    try:
        clean = re.sub(r"```json|```", "", resp).strip()
        return json.loads(clean)
    except Exception:
        return {"quality_score": 5, "accurate": False, "reason": "parse_error"}
