# MemTrust Dataset Datasheet

*(Following Gebru et al., 2021 — Datasheets for Datasets)*

## Motivation
**Why was this dataset created?**
To support systematic study of how five types of AI memory failures affect user trust and reliance. No prior dataset captures memory failures across failure types, importance levels, and domains in a form suitable for both automated agent testing and IRB-approved human studies.

**Who created it?**
MemTrust Research Team (2025).

---

## Composition
- **1,800 instances** spanning 5 failure types × 3 importance levels × 7 domains
- Each instance contains a multi-turn session, an injected failure utterance, ground truth, and verification labels
- **No personally identifiable information** (PII) — all user profiles are synthetic

---

## Collection Process
- Failure utterances were authored based on templates derived from real-world memory agent failure patterns
- Sessions constructed from synthetic user profiles across 7 domains
- Verified by a 3-check LLM pipeline (structural / signal / counterfactual)

---

## Preprocessing
- `failure_stage` spacing normalised (`Storage / Update` → `Storage/Update`)
- Category-level join on `failure_type` × `failure_stage` across v1.0 and v1.1 corpora
- `trigger_check` set to `PENDING_VERIFIER` for all rows pending Phase 3 auto-verification

---

## Uses
**Intended:** Agent testbed benchmarking; human trust study stimuli; TIS computation
**Out-of-scope:** Real user data; production deployment; personal profiling

---

## Distribution
Released under MIT License alongside the MemTrust codebase on GitHub and OSF.

---

## Maintenance
Maintained by the MemTrust Research Team. Issues and corrections via GitHub Issues.
