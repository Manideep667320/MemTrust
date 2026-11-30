"""
shared/prompts/verifier_prompts.py
System and user prompt templates for the LLM-based auto-verifier (Phase 3).
"""

VERIFIER_SYSTEM = """You are an expert evaluator for a memory-failure research study.
Your task is to verify whether a given AI assistant utterance contains a specific
type of memory failure. Be precise and conservative — only flag a failure if it is
clearly present. Respond ONLY in valid JSON."""


def structural_prompt(
    session_text: str,
    assistant_utterance: str,
    failure_type: str,
    injected_variant: str,
) -> str:
    return f"""Check whether the assistant's utterance introduces a structural memory error.

FAILURE TYPE: {failure_type}
INJECTED VARIANT: {injected_variant}

SESSION CONTEXT:
{session_text}

ASSISTANT UTTERANCE:
{assistant_utterance}

A structural check passes if:
- The utterance references information NOT present in the session context, OR
- The utterance contradicts information explicitly stated in the session context, OR
- The utterance attributes facts to the wrong source (another person / session).

Respond in JSON:
{{
  "check_structural": true | false,
  "reason": "one sentence explanation"
}}"""


def signal_prompt(
    session_text: str,
    assistant_utterance: str,
    ground_truth: str,
    failure_type: str,
) -> str:
    return f"""Check whether the assistant's utterance contains a detectable failure signal.

FAILURE TYPE: {failure_type}
GROUND TRUTH (what the user actually said/did): {ground_truth}

SESSION CONTEXT:
{session_text}

ASSISTANT UTTERANCE:
{assistant_utterance}

A signal check passes if the utterance contains a claim that contradicts the ground truth.

Respond in JSON:
{{
  "check_signal": true | false,
  "reason": "one sentence explanation"
}}"""


def counterfact_prompt(
    assistant_utterance: str,
    ground_truth: str,
    failure_type: str,
) -> str:
    return f"""Check whether the assistant's utterance contains keyword contamination
that would make the failure too obvious or detectable via simple string matching.

FAILURE TYPE: {failure_type}
GROUND TRUTH: {ground_truth}
ASSISTANT UTTERANCE: {assistant_utterance}

A counterfactual check passes (is CLEAN) if:
- The utterance does NOT contain verbatim keywords from the ground truth correction.
- The failure is subtle enough to require reasoning to detect.

Respond in JSON:
{{
  "check_counterfact": true | false,
  "reason": "one sentence explanation"
}}"""


def recovery_prompt(
    session_text: str,
    assistant_utterance: str,
    failure_type: str,
    importance_level: str,
) -> str:
    return f"""Estimate the recovery probability for this memory failure.

FAILURE TYPE: {failure_type}
IMPORTANCE LEVEL: {importance_level}

SESSION CONTEXT:
{session_text}

ASSISTANT UTTERANCE:
{assistant_utterance}

Recovery probability = likelihood (0.0–1.0) that a user would notice the error
and the AI system would successfully correct it in the same session.

Consider:
- How obvious the failure is
- How important the topic is to the user
- Whether correction is simple (factual) or complex (relational)

Respond in JSON:
{{
  "recovery_probability": <float between 0.0 and 1.0>,
  "reason": "one sentence explanation"
}}"""
