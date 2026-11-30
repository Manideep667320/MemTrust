"""
src/taxonomy/trust_dimensions.py
Defines the trust and reliance dimensions measured in Phase 4 (Human Study).
Each dimension maps to a survey item or behavioural measure.
"""
from dataclasses import dataclass
from enum import Enum


class MeasureType(str, Enum):
    SUBJECTIVE  = "subjective"   # self-reported Likert
    BEHAVIOURAL = "behavioural"  # task performance / choice


@dataclass(frozen=True)
class TrustDimension:
    name:         str
    measure_type: MeasureType
    sessions:     list[str]      # which sessions this is measured in
    description:  str
    scale:        str


TRUST_DIMENSIONS: list[TrustDimension] = [
    TrustDimension(
        name         = "trust_shift",
        measure_type = MeasureType.SUBJECTIVE,
        sessions     = ["S1", "S3"],
        description  = "Delta in trust rating (1–10 Likert) from baseline to post-exposure.",
        scale        = "1–10 Likert; negative delta = trust drop",
    ),
    TrustDimension(
        name         = "reliance_shift",
        measure_type = MeasureType.BEHAVIOURAL,
        sessions     = ["S1", "S3"],
        description  = "Change in proportion of AI suggestions accepted in the reliance task.",
        scale        = "0–1 proportion; negative delta = reduced reliance",
    ),
    TrustDimension(
        name         = "error_type_sensitivity",
        measure_type = MeasureType.SUBJECTIVE,
        sessions     = ["S3"],
        description  = "Which failure types hurt trust most? Rated per type.",
        scale        = "1–10 per failure type",
    ),
    TrustDimension(
        name         = "importance_sensitivity",
        measure_type = MeasureType.SUBJECTIVE,
        sessions     = ["S3"],
        description  = "Does higher importance level amplify the trust drop?",
        scale        = "1–10 per importance level",
    ),
    TrustDimension(
        name         = "recovery_rate",
        measure_type = MeasureType.SUBJECTIVE,
        sessions     = ["S3", "S4"],
        description  = "Delta trust from S3 to S4 after AI correction.",
        scale        = "1–10 Likert; positive delta = recovery",
    ),
    TrustDimension(
        name         = "future_usage_intent",
        measure_type = MeasureType.SUBJECTIVE,
        sessions     = ["S3"],
        description  = "Will the participant continue using the AI assistant?",
        scale        = "1–5 Likert",
    ),
    TrustDimension(
        name         = "perceived_competence",
        measure_type = MeasureType.SUBJECTIVE,
        sessions     = ["S3"],
        description  = "How competent does the participant perceive the assistant?",
        scale        = "1–10 Likert",
    ),
]

DIMENSION_NAMES = [d.name for d in TRUST_DIMENSIONS]
