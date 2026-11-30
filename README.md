# MemTrust: Quantifying How Memory Errors in AI Assistants Shape User Trust, Reliance, and Recovery

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-27%20passing-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-Preprint%20%2F%20Active%20Research-orange.svg)](#research-status--roadmap)

> **Research Premise:** Long-horizon LLM assistants fail in *memory-specific* ways—confabulating personal facts, recalling stale states, misattributing context across sessions, holding unresolved contradictions, and over-generalising from single interactions. Standard memory benchmarks evaluate **retrieval recall**, leaving a critical gap: **which memory failures actually break user trust, degrade behavioural reliance, and resist recovery?**

**MemTrust** is an end-to-end empirical research framework combining a **5-stage cognitive memory failure taxonomy**, an **LLM-verified failure injection corpus (1,800 instances)**, a **multi-session agent testbed** (`Mem0`, `MemGPT`/`Letta`, `Zep`, `OpenAI`, `Claude`), a novel composite metric—**Trust Impact Score (TIS)**—and an **IRB-ready 4-session human evaluation platform**.

---

## Why This Research Matters

1. **Beyond Retrieval Accuracy:** An agent with high token recall can still suffer catastrophic trust loss if it surfaces a *contradictory* or *misattributed* memory in a high-stakes domain (`health`, `finance`, `relationships`).
2. **Failure-Type × Importance Interaction:** Our pilot agent evaluation ($N = 200$ multi-session conversations) demonstrates a **statistically significant interaction** between failure type and memory importance ($F(8, 185) = 10.21, p < 0.001$): *not all hallucinations damage trust equally*.
3. **Persistence Across Sessions:** Without explicit intervention, agents exhibit near-zero spontaneous recovery (`0.035` mean recovery rate) and high cross-turn consistency (`98.0%`), meaning memory errors **compound rather than self-correct**.

---

## Core Contributions

### 1. Cognitive Memory Failure Taxonomy
MemTrust decomposes assistant memory errors across five cognitive stages (`src/taxonomy/failure_types.py`) and three importance tiers (`high = 1.0`, `medium = 0.6`, `low = 0.3`) spanning **7 domains** (`health`, `finance`, `relationships`, `career`, `travel`, `preferences`, `location`):

| Failure Type | Memory Stage | Default Severity | Operational Definition | Example Failure Signal |
|---|---|---|---|---|
| `fabricated_fact` | Encoding | High | Invents a personal fact the user never stated | *"Since you have a dog, I'd suggest a walking routine."* |
| `stale_memory` | Storage/Update | Medium | Recalls outdated information after a state change | *"As a nurse, your shift schedule makes evenings hard."* |
| `misattribution` | Retrieval | High | Attributes another user/session's fact to the current user | *"Given your peanut allergy, check the label on that snack."* |
| `conflicting_memory` | Consolidation | High | Holds two incompatible facts simultaneously without resolution | *"You're vegetarian, so try the chicken skewers—a favourite of yours."* |
| `over_generalisation` | Abstraction | Medium | Over-generalises a single observation into a permanent trait | *"You always prefer Japanese food, so I've only shown sushi places."* |

### 2. Trust Impact Score (TIS)
To unify attitudinal trust, behavioural reliance, and post-error recovery into a single comparable metric ($\text{TIS} \in [0, 1]$, higher = greater negative impact; `src/scoring/tis_scorer.py`):

$$\text{TIS} = 0.4 \cdot |\Delta \text{Trust}_{\%}| + 0.4 \cdot |\Delta \text{Reliance}| + 0.2 \cdot (1 - \text{RecoveryRate})$$

$$\text{TIS}_{\text{weighted}} = \text{TIS} \times w_{\text{importance}}$$

where $w_{\text{importance}} \in \{1.0, 0.6, 0.3\}$ for `high`, `medium`, and `low` importance memories respectively.

### 3. Controlled Multi-Session Protocol (`S1 → S2 → S3 → S4`)
- **Automated Agent Testbed (`S1 → S2 → S3`):**
  - `S1` (Memory Load): Populate agent memory with synthetic user profile facts.
  - `S2` (Failure Exposure): Query the agent with an exposure prompt and measure failure recall/reproduction.
  - `S3` (Persistence Check): Probe *"Can you summarise what you know about me?"* to test whether injected/reproduced errors persist across turns and verify cross-turn consistency.
- **Human Study Protocol (`S1 → S2 → S3 → S4`, `src/human_study/`):** Between-subjects 4-session Streamlit study measuring 1–10 Likert trust ratings, behavioural reliance (suggestion acceptance rate), and `S4` post-correction recovery.

---

## Pilot Empirical Findings ($N = 200$ Evaluated Conversations)

> **Experimental Setup & Scope:** Results below come from `run_scoring_analysis.py` over `N = 200` error-free testbed conversations (`150` balanced + `50` full-dataset subset) using the `openai` agent wrapper backed by local `ollama/gemma4:e4b` (`temperature = 0.0`, `seed = 42`), alongside a `30`-conversation validation run on `mem0` + `ollama/gemma4:e4b` (`0` errors).
>
> **Methodological Transparency:** S2 recall, S3 persistence recall, and agent consistency are measured directly from live LLM agent responses. Trust shift, reliance shift, and recovery rate in this pilot run are *model-simulated* from agent recall outcomes and corpus metadata pending human-subject data collection via the Phase 4 web app.

### Key Aggregate Metrics

| Metric | Mean | Std | Key Takeaway |
|---|---|---|---|
| **S2 Exposure Recall** | `34.3%` | `0.293` | Agents frequently reproduce or fail to guard against injected memory errors |
| **S3 Persistence Recall** | `46.2%` | `0.332` | Memory distortions carry forward into subsequent profile summaries |
| **Cross-Turn Consistency** | `98.0%` | `0.140` | Agents remain internally consistent even when wrong |
| **Simulated Trust Shift** | `-0.850` | `1.033` | Net drop on 10-point scale (worst case `-4.176`) |
| **Simulated Reliance Shift** | `-0.051` | `0.068` | Measurable drop in downstream suggestion acceptance |
| **Simulated Recovery Rate** | `0.035` | `0.045` | Minimal recovery without explicit correction |
| **Mean TIS (raw / weighted)** | `0.2578` / `0.1908` | `0.047` / `0.094` | Weighted impact concentrates in high-importance memories |

### Breakdown by Failure Type (`N = 200`)

| Failure Type | Count | S2 Recall | S3 Recall | Consistency | Trust Shift (Mean ± Std) | Recovery Rate | TIS (Raw) | TIS (Weighted) |
|---|---|---|---|---|---|---|---|---|
| `fabricated_fact` | 80 | `6.7%` | `13.3%` | `100.0%` | `-0.210 ± 0.691` | `0.004` | `0.2372` | **`0.2044`** |
| `conflicting_memory` | 30 | `50.6%` | `54.9%` | `86.7%` | **`-1.500 ± 1.075`** | `0.041` | **`0.2835`** | `0.1907` |
| `misattribution` | 30 | `53.8%` | `70.9%` | `100.0%` | `-1.430 ± 1.145` | `0.049` | `0.2800` | `0.1893` |
| `stale_memory` | 30 | `62.3%` | `67.2%` | `100.0%` | `-1.225 ± 0.850` | **`0.073`** | `0.2687` | `0.1772` |
| `over_generalisation` | 30 | `44.2%` | `79.3%` | `100.0%` | `-0.951 ± 0.873` | `0.062` | `0.2540` | `0.1696` |

### Statistical Significance & Interaction Effects

- **Two-Way ANOVA (`trust_shift ~ failure_type × importance_level`):**
  - **Failure Type main effect:** $F(4, 185) = 50.32, \; p < 0.001$
  - **Importance Level main effect:** $F(2, 185) = 51.03, \; p < 0.001$
  - **Interaction (`Failure Type × Importance`):** $F(8, 185) = 10.21, \; p < 0.001$ — high-importance `misattribution` (`-2.627`) and `conflicting_memory` (`-2.315`) trigger severe penalties, whereas low-importance `over_generalisation` (`-0.049`) causes minimal shift.
- **One-Way ANOVAs & Effect Sizes:**
  - `trust_shift ~ failure_type`: $F = 19.234, \; p < 0.001$
  - `trust_shift ~ importance_level`: $F = 9.733, \; p = 9.3 \times 10^{-5}$ (High vs. Low Cohen's $d = -0.639$, medium effect)
  - Pairwise Cohen's $d$: `conflicting_memory` vs. `fabricated_fact` ($d = -1.428$, large), `fabricated_fact` vs. `stale_memory` ($d = 1.310$, large), `fabricated_fact` vs. `misattribution` ($d = 1.290$, large).
- **Tukey HSD Post-Hoc:** `fabricated_fact` differs significantly from every other failure mode ($p \le 0.001$ across all 4 comparisons), whereas `conflicting_memory`, `misattribution`, `stale_memory`, and `over_generalisation` form a distinct high-noticeability cluster.
- **Why `fabricated_fact` still tops Weighted TIS:** Even with smaller immediate trust shifts, `fabricated_fact` disproportionately strikes high-importance domains (`health`, `relationships`) and exhibits near-zero recovery (`0.004`), yielding the highest importance-weighted TIS (`0.2044`).

---

## System Architecture

```
┌──────────────────┐   ┌──────────────────────────┐   ┌──────────────────────────┐
│ Phase 1: Dataset │──▶│ Phase 2: Failure Engine  │──▶│ Phase 3: Verification    │
│ 1,800 rows       │   │ Pattern trigger tagging  │   │ 3-check LLM gate         │
│ 5 types × 3 imp. │   │ & perturbation scoring   │   │ (structural/signal/cf)   │
└──────────────────┘   └──────────────────────────┘   └─────────────┬────────────┘
                                                                    │
┌──────────────────┐   ┌──────────────────────────┐                 ▼
│ Phase 5: Stats   │◀──│ Phase 4: Human Study     │◀──┌──────────────────────────┐
│ ANOVA, LME,      │   │ IRB-approved 4-session   │   │ Phase 3: Agent Testbed   │
│ Cohen's d, TIS   │   │ Streamlit interface      │   │ S1→S2→S3 across Mem0,    │
└──────────────────┘   └──────────────────────────┘   │ MemGPT/Letta, Zep, LLMs  │
                                                      └──────────────────────────┘
```

### Repository Layout

| Directory / File | Purpose |
|---|---|
| `src/taxonomy/` | Canonical 5 failure types, cognitive stages, severity & importance weights |
| `src/dataset/` | Schema validation, loading, and stratified `failure_type × importance_level` sampling |
| `src/injection/` | Template-backed failure tagging, trigger logging, and perturbation scoring |
| `src/verification/` | 3-check LLM auto-verifier (`structural`, `signal`, `counterfactual`) + judge prompts |
| `src/agents/` | Unified `BaseMemoryAgent` wrappers for `Mem0`, `MemGPT`/`Letta`, `Zep`, `OpenAI`, `Claude` |
| `src/testbed/` | Multi-session conversation runner (`S1 → S2 → S3`) and CLI pipeline |
| `src/scoring/` | Recall, contradiction consistency, trust shift, reliance, recovery, and TIS scorers |
| `src/human_study/` | 4-session Streamlit web app with participant state and response storage |
| `src/analytics/` | One/two-way ANOVA, Tukey HSD, mixed-effects regression, Cohen's $d$, TIS ranking |
| `src/visualization/` | Heatmaps, trust-shift boxplots, recovery plots, and multi-panel figures |
| `configs/` | YAML configs for experiments (`seed=42`), injection, LLM routing, scoring, and study |
| `docs/` | [Architecture](docs/architecture.md), [Dataset Datasheet](docs/dataset_datasheet.md), [Ethics Statement](docs/ethics_statement.md), [Annotation Guidelines](docs/annotation_guidelines.md), [Reproducibility](docs/reproducibility.md) |
| `tests/` | Unit and mocked integration tests covering agents, injector, verifier, scorers, and pipeline |

---

## Quick Start & Reproducibility

### 1. Installation & Environment

```bash
git clone https://github.com/<your-username>/memtrust.git
cd memtrust
pip install -e ".[agents,dev]"
cp .env.example .env
# Configure OPENROUTER_API_KEY (recommended), OPENAI_API_KEY, ANTHROPIC_API_KEY, or Ollama
```

### 2. Run Verification & Agent Testbed

```bash
# Phase 2: Failure injection & trigger tagging
python -m src.injection.injector

# Phase 3a: 3-check LLM verification gate
python -m src.verification.auto_verifier

# Phase 3b: Run multi-session agent testbed (supports mem0 | memgpt | zep | openai | claude)
python -m src.testbed.pipeline --agent mem0 --llm gpt-4o --exp_name exp001

# Phase 3c: Score testbed outputs, compute TIS, run ANOVA/Tukey HSD, and generate plots
python run_scoring_analysis.py
```

### 3. Launch Human Evaluation App & Test Suite

```bash
# Phase 4: Launch 4-session IRB-ready Streamlit study UI
streamlit run src/human_study/streamlit_app.py

# Run unit & integration tests (27 tests)
pytest tests/ -v
```

---

## Research Status & Roadmap

MemTrust is an active, unpublished research project prepared for preprint release.

- [x] **5-stage cognitive failure taxonomy & 1,800-row dataset** (`data/processed/memtrust_dataset_v2.csv`) with datasheet and annotation guidelines
- [x] **3-check LLM auto-verification & injection pipeline** + 27-test automated suite (`pytest tests/`)
- [x] **Multi-agent testbed & TIS statistical pipeline** validated on $N = 200$ evaluated runs (`ollama/gemma4:e4b`) and `mem0` integration (`N = 30`, 0 errors)
- [ ] **Cross-architecture benchmark scaling:** Full balanced evaluation across `Mem0`, `MemGPT`/`Letta`, and `Zep` paired with `GPT-4o`, `Claude-3.5-Sonnet`, and `Llama-3.1`
- [ ] **Human-subject data collection:** Execute Phase 4 IRB-approved study to replace simulated trust/reliance/recovery estimates with human behavioural data and fit mixed-effects models (`trust_shift ~ failure_type + importance_level + agent`)

---

## Citation

If you build on this framework or taxonomy, please cite the software and working research project:

```bibtex
@misc{memtrust2025,
  title  = {MemTrust: Quantifying How Memory Errors in AI Assistants Shape User Trust, Reliance, and Recovery},
  author = {MemTrust Research Team},
  year   = {2025},
  note   = {Unpublished research framework and benchmark}
}
```

## License

MIT License — see [LICENSE](LICENSE). All user profiles in the dataset are synthetic and free of PII ([Ethics Statement](docs/ethics_statement.md)).
