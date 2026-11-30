"""
shared/config.py
Central configuration — loads from .env and exposes typed settings.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).resolve().parent.parent.parent
DATA_DIR   = ROOT_DIR / os.getenv("DATA_DIR", "data/processed")
OUTPUT_DIR = ROOT_DIR / os.getenv("OUTPUT_DIR", "outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = DATA_DIR / "memtrust_dataset_v2.csv"

# ── LLM settings ─────────────────────────────────────────────────────────────
OPENAI_API_KEY       = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY    = os.getenv("ANTHROPIC_API_KEY", "")
OPENROUTER_API_KEY   = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL  = "https://openrouter.ai/api/v1"
DEFAULT_LLM          = os.getenv("DEFAULT_LLM", "gpt-4o")
TEMPERATURE          = float(os.getenv("TEMPERATURE", 0.0))
MAX_TOKENS           = int(os.getenv("MAX_TOKENS", 512))

# ── Memory agent keys ─────────────────────────────────────────────────────────
MEM0_API_KEY = os.getenv("MEM0_API_KEY", "")
ZEP_API_KEY  = os.getenv("ZEP_API_KEY", "")
ZEP_BASE_URL = os.getenv("ZEP_BASE_URL", "http://localhost:8000")

# ── Study constants ───────────────────────────────────────────────────────────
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

SUPPORTED_AGENTS = ["mem0", "memgpt", "zep"]

SUPPORTED_LLMS = ["gpt-4o", "claude-3-5-sonnet", "llama-3.1", "openrouter"]
