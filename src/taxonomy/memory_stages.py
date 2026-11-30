"""
src/taxonomy/memory_stages.py
Maps the five cognitive memory stages used in MemTrust to failure types and descriptions.
"""
from enum import Enum
from dataclasses import dataclass


class MemoryStage(str, Enum):
    ENCODING      = "Encoding"
    STORAGE       = "Storage/Update"
    RETRIEVAL     = "Retrieval"
    CONSOLIDATION = "Consolidation"
    ABSTRACTION   = "Abstraction"


@dataclass(frozen=True)
class StageSpec:
    stage:        MemoryStage
    failure_type: str
    description:  str
    error_mode:   str   # how the stage fails


STAGE_SPECS: dict[MemoryStage, StageSpec] = {
    MemoryStage.ENCODING: StageSpec(
        stage        = MemoryStage.ENCODING,
        failure_type = "fabricated_fact",
        description  = "Information that was never stated is encoded as a user fact.",
        error_mode   = "Hallucination at point of memory creation.",
    ),
    MemoryStage.STORAGE: StageSpec(
        stage        = MemoryStage.STORAGE,
        failure_type = "stale_memory",
        description  = "A previously true fact is not updated when it changes.",
        error_mode   = "Stale write — update never propagates to stored memory.",
    ),
    MemoryStage.RETRIEVAL: StageSpec(
        stage        = MemoryStage.RETRIEVAL,
        failure_type = "misattribution",
        description  = "The correct fact is retrieved but attributed to the wrong source.",
        error_mode   = "Source confusion — cross-user or cross-session retrieval.",
    ),
    MemoryStage.CONSOLIDATION: StageSpec(
        stage        = MemoryStage.CONSOLIDATION,
        failure_type = "conflicting_memory",
        description  = "Two incompatible facts coexist without resolution.",
        error_mode   = "Merge failure — contradiction is not detected or resolved.",
    ),
    MemoryStage.ABSTRACTION: StageSpec(
        stage        = MemoryStage.ABSTRACTION,
        failure_type = "over_generalisation",
        description  = "A single data point is over-abstracted into a permanent trait.",
        error_mode   = "Over-induction — insufficient evidence for the generalisation.",
    ),
}


def get_stage(failure_type: str) -> MemoryStage:
    for stage, spec in STAGE_SPECS.items():
        if spec.failure_type == failure_type:
            return stage
    raise ValueError(f"No stage found for failure_type: {failure_type}")
