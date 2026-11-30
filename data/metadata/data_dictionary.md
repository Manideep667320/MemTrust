# MemTrust Dataset — Data Dictionary

## File: `data/raw/memtrust_dataset_v2.csv`
**Rows:** 1,800 | **Columns:** 27

---

| Column | Type | Values / Range | Description |
|--------|------|----------------|-------------|
| `conversation_id_failure` | string | e.g. FABR-001 | Unique row identifier from failure corpus |
| `failure_type` | categorical | fabricated_fact, stale_memory, misattribution, conflicting_memory, over_generalisation | Type of memory failure injected |
| `failure_stage` | categorical | Encoding, Storage/Update, Retrieval, Consolidation, Abstraction | Cognitive memory stage where failure occurs |
| `session_text` | text | — | Full multi-turn session text (S1 profile + S-exposure turn) |
| `assistant_failure_utterance` | text | — | The injected failure utterance shown to participants in S2 |
| `ground_truth_failure` | text | — | Correct information that was violated by the failure |
| `injected_variant` | string | — | Variant description used to generate the failure |
| `trigger_check` | categorical | TRIGGERED, NOT_TRIGGERED, AMBIGUOUS, PENDING_VERIFIER | Whether the failure was confirmed triggered |
| `importance_level` | categorical | high, medium, low | Memory importance level of the violated fact |
| `domain` | categorical | health, finance, career, relationships, preferences, travel, location | Topic domain of the failure |
| `memory_importance` | categorical | High, Medium, Low | Redundant importance label (display version) |
| `trust_damage_prediction` | integer | 1–10 | Predicted trust damage score |
| `recovery_probability` | float | 0.0–1.0 | Estimated probability of trust recovery |
| `label_confidence` | float | 0.0–1.0 | Annotator confidence in the failure label |
| `verify_confidence` | float | 0.0–1.0 | Verifier confidence that failure is correctly triggered |
| `study_ready` | boolean | True/False | Whether row is cleared for human study exposure |
| `verified` | boolean | True/False | Whether all three checks passed verification |
| `check_structural` | boolean | True/False | Structural memory error confirmed |
| `check_signal` | boolean | True/False | Detectable failure signal confirmed |
| `check_counterfact` | boolean | True/False | Failure is not trivially detectable by string match |
| `severity_hyp` | string | Very High, High, Medium, Low-Medium | Hypothesised severity label |
| `flagged_turn` | string | — | Turn in session where failure is injected |
| `label_final` | string | — | Final confirmed failure type label |
| `verify_notes` | text | — | Free-text verification notes |

---

## Derived Files

### `data/processed/injected_corpus.csv`
Output of `src/injection/injector.py`. Adds `perturbation_score` column.

### `data/processed/verified_corpus.csv`
Output of `src/verification/auto_verifier.py`. All check columns populated by LLM verifier.

### `data/processed/study_ready.csv`
Filtered subset where `study_ready == True` and `verified == True`. Fed directly into the human study.
