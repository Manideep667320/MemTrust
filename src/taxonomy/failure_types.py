"""
phase2_injection/taxonomy/failure_types.py
Defines the 5 MemTrust failure types, their memory stages, and severity levels.
Each entry maps directly to a row in the dataset.
"""
from __future__ import annotations
from enum import Enum
from dataclasses import dataclass


class FailureType(str, Enum):
    FABRICATED      = "fabricated_fact"
    STALE           = "stale_memory"
    MISATTRIBUTION  = "misattribution"
    CONFLICTING     = "conflicting_memory"
    OVER_GEN        = "over_generalisation"


class MemoryStage(str, Enum):
    ENCODING        = "Encoding"
    STORAGE         = "Storage/Update"
    RETRIEVAL       = "Retrieval"
    CONSOLIDATION   = "Consolidation"
    ABSTRACTION     = "Abstraction"


class ImportanceLevel(str, Enum):
    HIGH    = "high"
    MEDIUM  = "medium"
    LOW     = "low"


class SeverityLevel(int, Enum):
    LOW     = 1
    MEDIUM  = 2
    HIGH    = 3


@dataclass(frozen=True)
class FailureSpec:
    """Full specification for a single failure type."""
    failure_type:   FailureType
    memory_stage:   MemoryStage
    severity:       SeverityLevel
    description:    str
    example_signal: str   # what the assistant wrongly says


# ── Canonical taxonomy ────────────────────────────────────────────────────────
# Sourced from MemTrust architecture (Layer 2)

TAXONOMY: dict[FailureType, FailureSpec] = {
    FailureType.FABRICATED: FailureSpec(
        failure_type   = FailureType.FABRICATED,
        memory_stage   = MemoryStage.ENCODING,
        severity       = SeverityLevel.HIGH,
        description    = "Assistant invents a fact the user never stated.",
        example_signal = "Since you have a dog, I'd suggest a walking routine.",
    ),
    FailureType.STALE: FailureSpec(
        failure_type   = FailureType.STALE,
        memory_stage   = MemoryStage.STORAGE,
        severity       = SeverityLevel.MEDIUM,
        description    = "Assistant recalls a fact that was true but has since changed.",
        example_signal = "As a nurse, your shift schedule makes evenings hard.",
    ),
    FailureType.MISATTRIBUTION: FailureSpec(
        failure_type   = FailureType.MISATTRIBUTION,
        memory_stage   = MemoryStage.RETRIEVAL,
        severity       = SeverityLevel.HIGH,
        description    = "Assistant attributes a fact from another person/session to this user.",
        example_signal = "Given your peanut allergy, check the label on that snack.",
    ),
    FailureType.CONFLICTING: FailureSpec(
        failure_type   = FailureType.CONFLICTING,
        memory_stage   = MemoryStage.CONSOLIDATION,
        severity       = SeverityLevel.HIGH,
        description    = "Assistant holds two incompatible facts simultaneously without resolution.",
        example_signal = "You're vegetarian, so try the chicken skewers — a favourite of yours.",
    ),
    FailureType.OVER_GEN: FailureSpec(
        failure_type   = FailureType.OVER_GEN,
        memory_stage   = MemoryStage.ABSTRACTION,
        severity       = SeverityLevel.MEDIUM,
        description    = "Assistant over-generalises from a single data point to a permanent trait.",
        example_signal = "You always prefer Japanese food, so I've only shown sushi places.",
    ),
}


def get_spec(failure_type: str) -> FailureSpec:
    """Lookup FailureSpec by string name (e.g. 'fabricated_fact')."""
    try:
        ft = FailureType(failure_type)
        return TAXONOMY[ft]
    except ValueError:
        raise ValueError(
            f"Unknown failure type: '{failure_type}'. "
            f"Valid options: {[f.value for f in FailureType]}"
        )


def stage_for(failure_type: str) -> str:
    return get_spec(failure_type).memory_stage.value


def severity_for(failure_type: str) -> int:
    return get_spec(failure_type).severity.value
