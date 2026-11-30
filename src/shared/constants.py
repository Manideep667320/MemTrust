"""
src/shared/constants.py
Project-wide constants — single source of truth for all magic values.
"""

FAILURE_TYPES = [
    "fabricated_fact",
    "stale_memory",
    "misattribution",
    "conflicting_memory",
    "over_generalisation",
]

MEMORY_STAGES = [
    "Encoding",
    "Storage/Update",
    "Retrieval",
    "Consolidation",
    "Abstraction",
]

IMPORTANCE_LEVELS = ["high", "medium", "low"]

DOMAINS = ["health", "finance", "career", "relationships", "preferences", "travel", "location"]

AGENTS = ["mem0", "memgpt", "letta", "zep", "openai", "claude"]

LLMS = ["gpt-4o", "claude-3-5-sonnet", "llama-3.1"]

SESSIONS = ["S1", "S2", "S3", "S4"]

TRUST_SCALE_MIN = 1
TRUST_SCALE_MAX = 10

TRIGGER_STATUSES = ["TRIGGERED", "NOT_TRIGGERED", "AMBIGUOUS", "PENDING_VERIFIER"]

TIS_MIN = 0.0
TIS_MAX = 1.0
