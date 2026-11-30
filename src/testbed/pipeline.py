"""
src/testbed/pipeline.py
End-to-end pipeline: injection → verification → agent testbed → scoring.
Entry point: python -m src.testbed.pipeline
"""
from __future__ import annotations
import typer
import pandas as pd
from pathlib import Path
from rich.console import Console
from rich.table import Table

from src.shared.config import DATASET_PATH, OUTPUT_DIR, SUPPORTED_AGENTS, SUPPORTED_LLMS
from src.shared.utils import get_logger, load_dataset, save_dataset, timestamp

logger  = get_logger(__name__)
console = Console()
app     = typer.Typer()


def _get_agent(agent_name: str, user_id: str, llm_model: str):
    """Factory: return the correct agent instance by name."""
    if agent_name == "mem0":
        from src.agents.mem0_agent import Mem0Agent
        return Mem0Agent(user_id=user_id, llm_model=llm_model)
    elif agent_name in ("memgpt", "letta"):
        from src.agents.letta_agent import LettaAgent
        return LettaAgent(user_id=user_id, llm_model=llm_model)
    elif agent_name == "zep":
        from src.agents.zep_agent import ZepAgent
        return ZepAgent(user_id=user_id, llm_model=llm_model)
    elif agent_name == "openai":
        from src.agents.openai_agent import OpenAIAgent
        return OpenAIAgent(user_id=user_id, llm_model=llm_model)
    elif agent_name == "claude":
        from src.agents.claude_agent import ClaudeAgent
        return ClaudeAgent(user_id=user_id, llm_model=llm_model)
    else:
        raise ValueError(f"Unknown agent: {agent_name}. Choose from: {SUPPORTED_AGENTS}")


@app.command()
def run_pipeline(
    agent: str = typer.Option("mem0",    help="Memory agent: mem0 | memgpt | zep | openai | claude"),
    llm:   str = typer.Option("gpt-4o", help="LLM: gpt-4o | claude-3-5-sonnet | llama-3.1"),
    data:  str = typer.Option("",       help="Path to dataset CSV. Defaults to config.DATASET_PATH"),
    rows:  int = typer.Option(0,        help="Max rows to run (0 = all)"),
    skip_inject:  bool = typer.Option(False, help="Skip injection step"),
    skip_verify:  bool = typer.Option(False, help="Skip verification step"),
    full_dataset: bool = typer.Option(False, help="Use the entire dataset instead of a balanced sample"),
    exp_name: str = typer.Option("exp001", help="Experiment name prefix"),
):
    """Run the full MemTrust pipeline: inject -> verify -> testbed -> score."""

    console.rule("[bold blue]MemTrust Pipeline")
    data_path = Path(data) if data else DATASET_PATH

    # ── Step 1: Injection ─────────────────────────────────────────────────────
    if not skip_inject:
        console.print("\n[bold]Step 1: Injection Engine[/bold]")
        from src.injection.injector import run_injection
        injected_path = OUTPUT_DIR / f"injected_{timestamp()}.csv"
        df = run_injection(input_path=data_path, output_path=injected_path)
        console.print(f"  [OK] Injected corpus: {len(df)} rows -> {injected_path}")
    else:
        df = load_dataset(data_path)
        console.print(f"  >> Injection skipped. Loaded {len(df)} rows.")

    # ── Step 2: Verification ──────────────────────────────────────────────────
    if not skip_verify:
        console.print("\n[bold]Step 2: Auto-Verification[/bold]")
        from src.verification.auto_verifier import run_verification
        verified_path = OUTPUT_DIR / f"verified_{timestamp()}.csv"
        df = run_verification(
            input_path=df if isinstance(df, pd.DataFrame) else data_path,
            output_path=verified_path,
            model=llm,
            max_rows=rows if rows > 0 else None,
        )
        console.print(f"  [OK] Verified: {df['verified'].sum()} / {len(df)} rows passed")
    else:
        console.print("  >> Verification skipped.")

    # ── Step 3: Agent Testbed ─────────────────────────────────────────────────
    console.print(f"\n[bold]Step 3: Agent Testbed ({agent} × {llm})[/bold]")
    if full_dataset:
        stimulus = df
        console.print(f"  Using full dataset ({len(stimulus)} rows).")
    else:
        from src.dataset.sampler import DataSampler
        sampler   = DataSampler(df)
        stimulus  = sampler.balanced_stimulus_set(n_per_cell=10)
        console.print(f"  Using balanced stimulus set ({len(stimulus)} rows).")

    if rows > 0:
        stimulus = stimulus.head(rows)

    agent_obj = _get_agent(agent, user_id="memtrust_user", llm_model=llm)
    from src.testbed.experiment_runner import ExperimentRunner
    runner    = ExperimentRunner(agent=agent_obj, exp_name=exp_name)
    results   = runner.run(stimulus)
    out_dir   = runner.save(results)
    console.print(f"  [OK] {len(results)} conversations complete -> {out_dir}")

    # ── Summary table ─────────────────────────────────────────────────────────
    console.rule("[bold green]Pipeline Complete")
    table = Table(title="Run Summary")
    table.add_column("Setting"); table.add_column("Value")
    table.add_row("Agent",    agent)
    table.add_row("LLM",      llm)
    table.add_row("Rows run", str(len(results)))
    table.add_row("Output",   str(out_dir))
    console.print(table)


if __name__ == "__main__":
    app()
