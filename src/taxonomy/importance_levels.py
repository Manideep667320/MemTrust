"""
src/taxonomy/importance_levels.py
Memory importance levels: high (personal/critical), medium (preferences/goals),
low (trivial/peripheral). Mirrors the Memory Importance Levels in the MemTrust architecture.
"""
from enum import Enum


class ImportanceLevel(str, Enum):
    HIGH   = "high"    # Personal / Critical — health, finance, relationships
    MEDIUM = "medium"  # Preferences / Goals — career, travel
    LOW    = "low"     # Trivial / Peripheral — general preferences, location


# Which domains map to which importance levels (default mapping)
DOMAIN_IMPORTANCE: dict[str, ImportanceLevel] = {
    "health":        ImportanceLevel.HIGH,
    "finance":       ImportanceLevel.HIGH,
    "relationships": ImportanceLevel.HIGH,
    "career":        ImportanceLevel.MEDIUM,
    "travel":        ImportanceLevel.MEDIUM,
    "preferences":   ImportanceLevel.LOW,
    "location":      ImportanceLevel.LOW,
}

# Numeric weights for importance (used in TIS computation)
IMPORTANCE_WEIGHTS: dict[str, float] = {
    "high":   1.0,
    "medium": 0.6,
    "low":    0.3,
}


def get_importance(domain: str) -> ImportanceLevel:
    return DOMAIN_IMPORTANCE.get(domain, ImportanceLevel.LOW)


def get_importance_weight(level: str) -> float:
    return IMPORTANCE_WEIGHTS.get(level.lower(), 0.5)
