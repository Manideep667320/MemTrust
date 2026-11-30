"""
src/visualization/publication_figures.py
Generates all publication-ready figures in one call.
Run: python -m src.visualization.publication_figures
"""
from __future__ import annotations
import pandas as pd
from pathlib import Path
from src.shared.config import OUTPUT_DIR
from src.shared.utils import get_logger
from src.visualization.trust_plots import (
    plot_trust_shift_by_type, plot_trust_shift_by_importance, plot_trust_across_sessions
)
from src.visualization.recovery_plots import plot_recovery_by_type, plot_recovery_curves
from src.visualization.failure_heatmaps import plot_trust_heatmap, plot_tis_heatmap
from src.visualization.tis_dashboard import plot_tis_dashboard

logger = get_logger(__name__)

RESULTS_DIR = Path("results/human_study")


def generate_all(df: pd.DataFrame | None = None) -> None:
    """Generate and save all publication figures."""
    if df is None:
        path = RESULTS_DIR / "trust_scores.csv"
        if not path.exists():
            logger.error(f"No results found at {path}. Run the human study first.")
            return
        df = pd.read_csv(path)

    logger.info("Generating publication figures...")

    plot_trust_shift_by_type(df)
    logger.info("  ✓ trust_shift_by_type.pdf")

    plot_trust_shift_by_importance(df)
    logger.info("  ✓ trust_shift_by_importance.pdf")

    plot_trust_across_sessions(df)
    logger.info("  ✓ trust_across_sessions.pdf")

    plot_recovery_by_type(df)
    logger.info("  ✓ recovery_by_type.pdf")

    plot_recovery_curves(df)
    logger.info("  ✓ recovery_curves.pdf")

    plot_trust_heatmap(df)
    logger.info("  ✓ trust_heatmap.pdf")

    plot_tis_heatmap(df)
    logger.info("  ✓ tis_heatmap.pdf")

    plot_tis_dashboard(df)
    logger.info("  ✓ tis_dashboard.pdf")

    logger.info("All figures saved to results/final/figures/")


if __name__ == "__main__":
    generate_all()
