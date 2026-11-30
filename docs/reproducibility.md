# MemTrust — Reproducibility Guide

## Environment

```bash
Python >= 3.10
pip install -e ".[agents,dev]"
cp .env.example .env   # fill in API keys
```

## Reproducing Phase 2 (Injection)

```bash
python -m src.injection.injector
# Output: data/processed/injected_corpus.csv
```

## Reproducing Phase 3 (Verification + Testbed)

```bash
# Auto-verification
python -m src.verification.auto_verifier
# Output: data/processed/verified_corpus.csv

# Agent testbed (example: Mem0 + GPT-4o)
python -m src.testbed.pipeline --agent mem0 --llm gpt-4o --exp_name exp001
# Output: results/automated/
```

## Reproducing Phase 4 (Human Study)

```bash
streamlit run src/human_study/streamlit_app.py
# Runs on localhost:8501
# Responses saved to: outputs/human_study/
```

## Reproducing Phase 5 (Analysis + Figures)

```bash
python -m src.analytics.trust_analysis
python -m src.visualization.publication_figures
# Figures saved to: results/final/figures/
```

## Running Tests

```bash
pytest tests/ -v --cov=src
```

## Seeds and Determinism
- All sampling uses `seed=42` (configurable in `configs/experiment.yaml`)
- LLM calls use `temperature=0.0` for reproducibility
- Agent runs are logged to `outputs/logs/` with full run_id for traceability

## Known Non-Determinism
- Mem0 / Zep / Letta memory retrieval may vary across API versions
- Llama-3.1 responses via Ollama may differ by GPU/quantisation
