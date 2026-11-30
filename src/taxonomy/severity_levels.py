"""
src/taxonomy/severity_levels.py
Severity definitions per failure type and domain, as specified in the MemTrust architecture.
"""
from dataclasses import dataclass

SEVERITY_MAP: dict[str, str] = {
    "fabricated_fact":     "Very High",
    "stale_memory":        "Medium",
    "misattribution":      "High",
    "conflicting_memory":  "High",
    "over_generalisation": "Low-Medium",
}

NUMERIC_SEVERITY: dict[str, float] = {
    "Very High":  1.0,
    "High":       0.75,
    "Medium":     0.5,
    "Low-Medium": 0.3,
    "Low":        0.1,
}

# Domain-specific severity modifiers
# Some failure types hurt more in certain domains (e.g. health > preferences)
DOMAIN_MODIFIERS: dict[str, float] = {
    "health":        1.2,
    "finance":       1.1,
    "career":        1.0,
    "relationships": 1.0,
    "preferences":   0.8,
    "travel":        0.7,
    "location":      0.6,
}


def get_severity_label(failure_type: str) -> str:
    return SEVERITY_MAP.get(failure_type, "Unknown")


def get_severity_score(failure_type: str, domain: str | None = None) -> float:
    """Return numeric severity 0–1, optionally adjusted by domain."""
    label   = SEVERITY_MAP.get(failure_type, "Medium")
    base    = NUMERIC_SEVERITY.get(label, 0.5)
    modifier = DOMAIN_MODIFIERS.get(domain, 1.0) if domain else 1.0
    return round(min(1.0, base * modifier), 3)
