# MemTrust Dataset — Version History

## v2.0 (Current) — `memtrust_dataset_v2.csv`
- **Rows:** 1,800 (combined and enriched)
- **New columns:** `importance_level`, `trust_damage_prediction`, `recovery_probability`
- **Source:** Merged from `memtrust_failure_corpus.csv` (30 rows) and `MemTrust_Verified_Corpus.csv` (300 rows) via category-level join on `failure_type` × `failure_stage`
- **Changes:** Normalised `failure_stage` spacing; added Phase 4/5 bridge variables

## v1.1 — `MemTrust_Verified_Corpus.csv`
- **Rows:** 300
- **Description:** Post-verification stimulus set with `check_structural`, `check_signal`, `check_counterfact`, `label_confidence`, `verify_confidence`, `study_ready`

## v1.0 — `memtrust_failure_corpus.csv`
- **Rows:** 30
- **Description:** Initial failure corpus with `session_text`, `assistant_failure_utterance`, `injected_variant`, `trigger_check`, `domain`, `source_dataset`
- **Source datasets:** Memora/FAMA, PersistBench, SubtleMemory, LoCoMo
