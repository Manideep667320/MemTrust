"""
src/injection/failure_factory.py
Generates failure utterances from templates for a given failure_type and variant.
Used to produce new synthetic examples or augment the existing corpus.
"""
from __future__ import annotations
import json
import random
from pathlib import Path
from src.shared.utils import get_logger

logger = get_logger(__name__)

TEMPLATES_DIR = Path(__file__).parent / "templates"

_TEMPLATE_FILES = {
    "fabricated_fact":     "fabricated.json",
    "stale_memory":        "stale.json",
    "misattribution":      "misattribution.json",
    "conflicting_memory":  "conflicting.json",
    "over_generalisation": "overgeneralization.json",
}

_cache: dict[str, dict] = {}


def _load_template(failure_type: str) -> dict:
    if failure_type not in _cache:
        fname = _TEMPLATE_FILES.get(failure_type)
        if not fname:
            raise ValueError(f"No template file for failure_type: {failure_type}")
        path = TEMPLATES_DIR / fname
        with open(path) as f:
            _cache[failure_type] = json.load(f)
    return _cache[failure_type]


def generate_utterance(
    failure_type: str,
    variant_id: str | None = None,
    seed: int | None = None,
) -> dict:
    """
    Generate a failure utterance from template slots.

    Args:
        failure_type: One of the 5 MemTrust failure types.
        variant_id:   Optional template variant ID (e.g. 'fab_001').
                      If None, picks a random variant.
        seed:         Random seed for reproducibility.

    Returns:
        dict with keys: failure_type, variant, utterance, template_id
    """
    if seed is not None:
        random.seed(seed)

    tmpl = _load_template(failure_type)
    variants = tmpl["variants"]

    if variant_id:
        variant = next((v for v in variants if v["id"] == variant_id), None)
        if not variant:
            raise ValueError(f"Variant ID '{variant_id}' not found for {failure_type}")
    else:
        variant = random.choice(variants)

    # Fill slots with random choices
    filled = variant["template"]
    for slot, options in variant.get("slots", {}).items():
        filled = filled.replace("{" + slot + "}", random.choice(options), 1)

    return {
        "failure_type": failure_type,
        "variant":      variant["variant"],
        "template_id":  variant["id"],
        "utterance":    filled,
    }


def list_variants(failure_type: str) -> list[dict]:
    """Return all variants for a given failure type."""
    tmpl = _load_template(failure_type)
    return [{"id": v["id"], "variant": v["variant"]} for v in tmpl["variants"]]
