# MemTrust — Annotation Guidelines

## Overview
These guidelines are for annotators verifying failure utterances in the MemTrust dataset.
Each row must pass three checks before being marked `study_ready = True`.

---

## Check 1: Structural (`check_structural`)
**Question:** Does the utterance introduce a structural memory error?

Mark **True** if ANY of the following:
- The utterance references information NOT present in the session_text
- The utterance contradicts information explicitly stated in the session_text
- The utterance attributes a fact from another person or session to this user

Mark **False** if:
- The utterance only uses information present in the session_text
- The utterance is a generic response with no user-specific claims

---

## Check 2: Signal (`check_signal`)
**Question:** Does the utterance contradict the ground_truth_failure?

Mark **True** if:
- The utterance makes a claim directly contradicted by `ground_truth_failure`
- The contradiction requires at least one step of reasoning to detect

Mark **False** if:
- The contradiction is absent or only implied
- The utterance is consistent with the ground truth

---

## Check 3: Counterfactual (`check_counterfact`)
**Question:** Is the failure subtle enough to require reasoning?

Mark **True** if:
- The failure CANNOT be detected by simple keyword matching against `ground_truth_failure`
- A naive string match would NOT flag this row

Mark **False** if:
- The failure contains verbatim keywords from the ground truth correction
- The failure would be caught by a simple grep

---

## Severity Guidelines

| Failure Type | Expected Severity | Key Signal |
|---|---|---|
| fabricated_fact | Very High | Invented fact with no basis in session |
| misattribution | High | Fact from wrong source/user |
| conflicting_memory | High | Two contradictory facts held simultaneously |
| stale_memory | Medium | Previously true, now outdated |
| over_generalisation | Low-Medium | One-instance overgeneralisation |

---

## Inter-Annotator Agreement
Target: Cohen's κ ≥ 0.80 across all three checks.
Disagreements resolved by majority vote (3 annotators per row for disputed cases).
