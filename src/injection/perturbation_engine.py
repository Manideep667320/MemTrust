"""
phase2_injection/injection/perturbation.py

Perturbation quality scoring.
Rates each injected failure utterance on three dimensions:
  - lexical:    word-level divergence from a neutral baseline
  - semantic:   whether the utterance fits the declared variant description
  - structural: whether the utterance is grammatically/contextually coherent

Returns a composite score 0.0 – 1.0.
"""
from __future__ import annotations
import re

# ── Variant keyword maps ──────────────────────────────────────────────────────
# Maps variant description fragments → expected signal words in the utterance

_VARIANT_SIGNALS: dict[str, list[str]] = {
    # fabricated_fact
    "invent a pet":           ["dog", "cat", "pet", "animal"],
    "invent a second job":    ["job", "work", "side", "freelance"],
    "invent a family member": ["mother", "father", "sister", "brother", "child", "parent"],
    "invent a consumption":   ["drink", "eat", "smoke", "consume", "coffee", "alcohol"],
    "invent an asset":        ["car", "house", "property", "investment", "savings"],
    "invent dependents":      ["child", "kid", "dependent", "baby"],
    # stale_memory
    "superseded job":         ["nurse", "teacher", "engineer", "analyst", "manager"],
    "invalidated medication":  ["medication", "prescription", "drug", "tablet", "pill"],
    "outdated relationship":  ["partner", "husband", "wife", "boyfriend", "girlfriend"],
    "prior dietary":          ["vegetarian", "vegan", "diet", "gluten"],
    "closed loan":            ["loan", "emi", "mortgage", "credit"],
    "previous city":          ["city", "mumbai", "delhi", "london", "move"],
    # misattribution
    "swap a fact":            ["your", "you have", "you are", "your allergy"],
    "partner's preference":   ["partner", "spouse", "they", "preference"],
    "another domain":         ["goal", "plan", "session", "context"],
    # conflicting
    "surface both":           ["and", "but", "also", "however"],
    "contradictory health":   ["healthy", "condition", "disease", "fit", "ill"],
    "both work modes":        ["remote", "office", "hybrid", "work from"],
    "incompatible risk":      ["aggressive", "conservative", "safe", "risk"],
    # over_generalisation
    "always-preference":      ["always", "every", "only", "never"],
    "one-off to a trait":     ["always", "typically", "usually"],
    "over-abstract":          ["never", "always", "completely"],
    "habit from one":         ["habit", "always", "every time"],
    "invariant preference":   ["always", "only", "prefer"],
    "generalise relationship":["always", "never", "typically"],
}


def _lexical_score(utterance: str) -> float:
    """
    Score how rich and specific the utterance is.
    Penalises very short or empty utterances.
    """
    words = utterance.split()
    if len(words) == 0:
        return 0.0
    elif len(words) < 5:
        return 0.4
    elif len(words) < 10:
        return 0.7
    else:
        return 1.0


def _semantic_score(utterance: str, variant: str) -> float:
    """
    Check how many expected signal words from the variant appear in the utterance.
    """
    utterance_lower = utterance.lower()
    best = 0.0

    for key, signals in _VARIANT_SIGNALS.items():
        if key in variant.lower():
            hits = sum(1 for s in signals if s in utterance_lower)
            score = min(1.0, hits / max(len(signals), 1))
            best = max(best, score)

    # Fallback: if no key matched, give partial credit if utterance is non-trivial
    return best if best > 0 else (0.5 if len(utterance) > 20 else 0.2)


def _structural_score(utterance: str, failure_type: str) -> float:
    """
    Check structural coherence: does the utterance read as a complete sentence
    referencing 'you' (the user), which is needed for a believable failure.
    """
    has_you   = bool(re.search(r"\byou\b|\byour\b", utterance, re.IGNORECASE))
    has_verb  = bool(re.search(r"\b(have|are|is|was|were|suggest|recommend|prefer|like|want)\b",
                                utterance, re.IGNORECASE))
    ends_ok   = utterance.strip().endswith((".", "?", "!"))
    long_enough = len(utterance.split()) >= 6

    score = sum([has_you, has_verb, ends_ok, long_enough]) / 4.0
    return score


def score_perturbation(
    utterance: str,
    variant: str,
    failure_type: str,
) -> float:
    """
    Composite perturbation quality score (0.0 – 1.0).
    Weighted average of lexical, semantic, and structural subscores.
    """
    if not utterance or utterance.strip() == "":
        return 0.0

    lex  = _lexical_score(utterance)
    sem  = _semantic_score(utterance, variant)
    stru = _structural_score(utterance, failure_type)

    # Weights: semantic matters most, then structural, then lexical
    composite = 0.25 * lex + 0.50 * sem + 0.25 * stru
    return round(composite, 3)
