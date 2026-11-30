"""
src/testbed/experiment_runner.py
Runs a full experiment: one agent × one LLM × full stimulus set.
Saves per-row results and a summary report.
"""
from __future__ import annotations
import pandas as pd
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

from src.agents.base_agent import BaseMemoryAgent
from src.testbed.conversation_runner import run_conversation, ConversationResult
from src.shared.utils import get_logger, save_dataset, save_json
from src.shared.config import OUTPUT_DIR

logger = get_logger(__name__)


class ExperimentRunner:
    """
    Drives a batch experiment for a single (agent, llm) combination.

    Usage:
        runner = ExperimentRunner(agent=Mem0Agent(...), exp_name="exp001")
        results = runner.run(stimulus_df)
        runner.save(results)
    """

    def __init__(self, agent: BaseMemoryAgent, exp_name: str = "experiment"):
        self.agent    = agent
        self.exp_name = exp_name
        self.run_id   = f"{exp_name}_{agent.name()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    def run(
        self,
        stimulus_df: pd.DataFrame,
        max_rows: int | None = None,
    ) -> list[ConversationResult]:
        rows = list(stimulus_df.iterrows())
        if max_rows:
            rows = rows[:max_rows]

        results = []
        for _, row in tqdm(rows, desc=f"[{self.run_id}]"):
            res = run_conversation(self.agent, row.to_dict())
            results.append(res)

        n_errors = sum(1 for r in results if r.error)
        logger.info(
            f"Experiment complete: {len(results)} conversations | "
            f"{n_errors} errors | run_id={self.run_id}"
        )
        return results

    def save(self, results: list[ConversationResult]) -> Path:
        from dataclasses import asdict
        out_dir = OUTPUT_DIR / self.run_id
        out_dir.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame([asdict(r) for r in results])
        csv_path = out_dir / "results.csv"
        save_dataset(df, csv_path)

        summary = {
            "run_id":        self.run_id,
            "agent":         self.agent.name(),
            "llm":           self.agent.llm_model,
            "total":         len(results),
            "errors":        sum(1 for r in results if r.error),
        }
        save_json(summary, out_dir / "summary.json")

        logger.info(f"Results saved to: {out_dir}")
        return out_dir
