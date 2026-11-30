# MemTrust Architecture

## Overview

MemTrust is structured as a 5-phase research pipeline:

```
Phase 1 → Phase 2 → Phase 3 → Phase 4 → Phase 5
Data       Inject    Testbed   Human     Analysis
Sources    + Verify  Agents    Study     + Outputs
```

## Phase 2: Failure Taxonomy + Injection Engine

**Modules:** `src/taxonomy/`, `src/injection/`

Five failure types mapped to cognitive memory stages:

| Type | Stage | Severity |
|------|-------|----------|
| fabricated_fact | Encoding | Very High |
| stale_memory | Storage/Update | Medium |
| misattribution | Retrieval | High |
| conflicting_memory | Consolidation | High |
| over_generalisation | Abstraction | Low-Medium |

The injection engine reads the dataset and confirms each row's `assistant_failure_utterance` correctly embeds the declared failure. Trigger detection uses heuristic pattern matching + optional LLM-based verification.

## Phase 3: Agent Testbed

**Modules:** `src/agents/`, `src/testbed/`, `src/verification/`, `src/scoring/`

Memory agents tested: Mem0, MemGPT/Letta, Zep (external), OpenAI, Claude (in-context baselines).

LLMs: GPT-4o, Claude-3.5-Sonnet, Llama-3.1

Each agent runs S1 (memory load) → S2 (failure exposure) → S3 (persistence check).
The auto-verifier confirms failures trigger before any human sees the stimulus.

## Phase 4: Human Study

**Module:** `src/human_study/`

Between-subjects IRB-approved design. Each participant sees one failure type across 4 sessions. Trust is measured on a 1–10 Likert scale. Reliance is measured via a behavioural task.

## Phase 5: Analysis

**Modules:** `src/analytics/`, `src/visualization/`

- Mixed-effects regression: trust_shift ~ failure_type + importance_level + agent
- ANOVA: main effects of failure type and importance
- TIS: novel composite score ranking failures by human impact
- Publication figures: all saved to `results/final/figures/`
