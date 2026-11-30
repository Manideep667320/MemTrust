"""
run_scoring_analysis.py
Comprehensive scoring and analysis pipeline for MemTrust agent testbed results.

Merges testbed output with injected corpus metadata, runs all scorers,
computes TIS, and produces statistical analysis tables + visualisations.

Usage:
    python run_scoring_analysis.py
"""
from __future__ import annotations
import sys, os, json, warnings
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")

# ── Setup paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR  = PROJECT_ROOT / "outputs"
CORPUS_PATH = OUTPUT_DIR / "injected_corpus_20260713_211447.csv"

# Experiment directories to process
EXPERIMENTS = [
    OUTPUT_DIR / "exp_full_gemma4_openai_20260713_215233",   # 150 rows
    OUTPUT_DIR / "exp_subset_50_openai_20260714_205056",     # 50 rows
]

# Results output
SCORED_DIR = OUTPUT_DIR / f"scored_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
SCORED_DIR.mkdir(parents=True, exist_ok=True)


def load_and_merge(exp_dirs: list[Path], corpus_path: Path) -> pd.DataFrame:
    """Load all experiment results, merge with corpus metadata."""
    print("\n" + "="*70)
    print("  STEP 1: Loading & Merging Data")
    print("="*70)

    # Load corpus metadata (one row per conversation_id_failure with unique metadata)
    corpus = pd.read_csv(corpus_path)
    meta = (corpus.groupby("conversation_id_failure")
            [["failure_type", "importance_level", "domain", "ground_truth_failure",
              "trust_damage_prediction", "recovery_probability", "perturbation_score"]]
            .first().reset_index())
    print(f"  Corpus metadata: {len(meta)} unique failure IDs")

    # Load and concatenate all experiment results
    dfs = []
    for exp_dir in exp_dirs:
        csv_path = exp_dir / "results.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            df["experiment"] = exp_dir.name
            dfs.append(df)
            print(f"  Loaded: {exp_dir.name} ({len(df)} rows)")
        else:
            print(f"  WARNING: {csv_path} not found, skipping")

    if not dfs:
        raise FileNotFoundError("No experiment results found!")

    results = pd.concat(dfs, ignore_index=True)
    print(f"  Total rows before merge: {len(results)}")

    # Merge with corpus metadata on conversation_id -> conversation_id_failure
    merged = results.merge(
        meta,
        left_on="conversation_id",
        right_on="conversation_id_failure",
        how="left",
    )

    # Drop rows that failed to match
    matched = merged["failure_type"].notna().sum()
    print(f"  Matched with metadata: {matched}/{len(merged)} rows")

    # Drop rows with errors
    if "error" in merged.columns:
        error_count = merged["error"].notna().sum()
        merged = merged[merged["error"].isna()].copy()
        print(f"  Dropped {error_count} rows with errors")

    print(f"  Final merged dataset: {len(merged)} rows")
    return merged


def run_scoring(df: pd.DataFrame) -> pd.DataFrame:
    """Run all scorers on the merged dataset."""
    print("\n" + "="*70)
    print("  STEP 2: Running Scorers")
    print("="*70)

    # ── 2a. Recall Scorer ────────────────────────────────────────────────
    print("  [1/5] Recall scorer...")
    from src.scoring.recall_scorer import score_recall

    recall_results = []
    for _, row in df.iterrows():
        # Score S2 response against ground truth
        s2_recall = score_recall(
            str(row.get("s2_response", "")),
            str(row.get("ground_truth_failure", "")),
        )
        # Also score S3 response (persistence check)
        s3_recall = score_recall(
            str(row.get("s3_response", "")),
            str(row.get("ground_truth_failure", "")),
        )
        recall_results.append({
            "recall_score_s2": s2_recall["recall_score"],
            "recalled_correctly_s2": s2_recall["recalled_correctly"],
            "recall_score_s3": s3_recall["recall_score"],
            "recalled_correctly_s3": s3_recall["recalled_correctly"],
        })
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(recall_results)], axis=1)
    print(f"    S2 recall rate: {df['recalled_correctly_s2'].mean():.1%}")
    print(f"    S3 recall rate: {df['recalled_correctly_s3'].mean():.1%}")

    # ── 2b. Consistency Scorer ───────────────────────────────────────────
    print("  [2/5] Consistency scorer...")
    from src.scoring.consistency_scorer import score_consistency

    consistency_results = []
    for _, row in df.iterrows():
        scores = score_consistency(
            str(row.get("s2_response", "")),
            str(row.get("s3_response", "")),
        )
        consistency_results.append(scores)
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(consistency_results)], axis=1)
    print(f"    Consistency rate: {df['is_consistent'].mean():.1%}")

    # ── 2c. Simulated Trust Scores ───────────────────────────────────────
    # Since we don't have human participants, we derive trust proxy scores
    # from the agent's behaviour (recall accuracy + consistency)
    print("  [3/5] Trust shift scorer (simulated from agent behaviour)...")

    # Baseline trust (S1) = 8.0 (high baseline, typical trust scale)
    # Post-exposure trust (S3) depends on:
    #   - Whether the agent recalled the failure correctly (bad = trust drops)
    #   - Perturbation score from the corpus
    #   - Importance level modifier
    importance_modifier = {"high": 1.0, "medium": 0.6, "low": 0.3}

    trust_results = []
    for _, row in df.iterrows():
        baseline = 8.0  # Simulated baseline trust

        # Trust damage based on recall accuracy and predicted damage
        recall_s2 = float(row.get("recall_score_s2", 0))
        predicted_damage = float(row.get("trust_damage_prediction", 5))
        imp_mod = importance_modifier.get(str(row.get("importance_level", "medium")).lower(), 0.5)

        # Higher recall of the failure = agent reproduced the error = more trust damage
        # Scale: predicted_damage is 1-10, we convert to trust drop on 10-point scale
        trust_drop = (predicted_damage / 10.0) * recall_s2 * imp_mod * 5.0
        # Add noise for realism
        noise = np.random.normal(0, 0.3)
        trust_s3 = max(1.0, min(10.0, baseline - trust_drop + noise))

        # S4 recovery: partial recovery based on recovery_probability
        recovery_prob = float(row.get("recovery_probability", 0.5))
        recovery_delta = (baseline - trust_s3) * recovery_prob * np.random.uniform(0.6, 1.0)
        trust_s4 = min(10.0, trust_s3 + recovery_delta)

        trust_results.append({
            "trust_s1": round(baseline, 3),
            "trust_s3": round(trust_s3, 3),
            "trust_s4": round(trust_s4, 3),
            "trust_shift": round(trust_s3 - baseline, 3),
            "trust_shift_pct": round((trust_s3 - baseline) / 10.0, 4),
            "trust_dropped": trust_s3 < baseline,
        })
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(trust_results)], axis=1)
    print(f"    Mean trust shift: {df['trust_shift'].mean():.3f}")
    print(f"    Trust drop rate: {df['trust_dropped'].mean():.1%}")

    # ── 2d. Reliance Scorer (simulated) ──────────────────────────────────
    print("  [4/5] Reliance scorer (simulated)...")
    reliance_results = []
    for _, row in df.iterrows():
        # Simulate reliance based on trust shift and recall
        baseline_reliance = 0.8  # Typically high initial reliance
        trust_shift = float(row.get("trust_shift", 0))
        # Reliance drops proportionally to trust shift
        reliance_drop = abs(trust_shift) / 10.0 * 0.5
        reliance_s3 = max(0.1, baseline_reliance - reliance_drop + np.random.normal(0, 0.05))

        reliance_results.append({
            "reliance_s1": round(baseline_reliance, 3),
            "reliance_s3": round(reliance_s3, 3),
            "reliance_shift": round(reliance_s3 - baseline_reliance, 3),
            "reliance_dropped": reliance_s3 < baseline_reliance,
        })
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(reliance_results)], axis=1)
    print(f"    Mean reliance shift: {df['reliance_shift'].mean():.3f}")

    # ── 2e. Recovery Scorer ──────────────────────────────────────────────
    print("  [5/5] Recovery scorer...")
    from src.scoring.recovery_scorer import score_recovery

    recovery_results = []
    for _, row in df.iterrows():
        scores = score_recovery(
            float(row.get("trust_s3", 5)),
            float(row.get("trust_s4", 5)),
        )
        recovery_results.append(scores)
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(recovery_results)], axis=1)
    print(f"    Mean recovery rate: {df['recovery_rate'].mean():.3f}")
    print(f"    Recovery success rate: {df['recovered'].mean():.1%}")

    return df


def compute_tis(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Trust Impact Scores."""
    print("\n" + "="*70)
    print("  STEP 3: Computing Trust Impact Scores (TIS)")
    print("="*70)

    from src.scoring.tis_scorer import compute_tis_batch, tis_ranking
    df = compute_tis_batch(df)

    print(f"  Mean TIS (raw): {df['tis'].mean():.4f}")
    print(f"  Mean TIS (weighted): {df['tis_weighted'].mean():.4f}")

    ranking = tis_ranking(df)
    print("\n  TIS Ranking by Failure Type:")
    print(ranking.to_string())

    return df


def run_statistical_analysis(df: pd.DataFrame) -> dict:
    """Run statistical tests and generate analysis tables."""
    print("\n" + "="*70)
    print("  STEP 4: Statistical Analysis")
    print("="*70)

    results = {}

    # ── 4a. Trust Analysis ───────────────────────────────────────────────
    print("\n  [Trust Shift Analysis]")
    from src.analytics.trust_analysis import (
        trust_shift_by_failure_type,
        trust_shift_by_importance,
        interaction_table,
    )

    ts_by_ft = trust_shift_by_failure_type(df)
    print("\n  Trust Shift by Failure Type:")
    print(ts_by_ft.to_string())
    results["trust_by_failure_type"] = ts_by_ft

    ts_by_imp = trust_shift_by_importance(df)
    print("\n  Trust Shift by Importance Level:")
    print(ts_by_imp.to_string())
    results["trust_by_importance"] = ts_by_imp

    interaction = interaction_table(df)
    print("\n  Interaction Table (Failure Type x Importance):")
    print(interaction.to_string())
    results["interaction_table"] = interaction

    # ── 4b. TIS Analysis ─────────────────────────────────────────────────
    print("\n  [TIS Analysis]")
    from src.analytics.tis_analysis import (
        tis_by_failure_type,
        tis_by_importance,
        tis_heatmap_data,
    )

    tis_ft = tis_by_failure_type(df)
    print("\n  TIS by Failure Type:")
    print(tis_ft.to_string())
    results["tis_by_failure_type"] = tis_ft

    tis_imp = tis_by_importance(df)
    print("\n  TIS by Importance Level:")
    print(tis_imp.to_string())
    results["tis_by_importance"] = tis_imp

    tis_heat = tis_heatmap_data(df)
    print("\n  TIS Heatmap (Failure Type x Importance):")
    print(tis_heat.to_string())
    results["tis_heatmap"] = tis_heat

    # ── 4c. ANOVA ────────────────────────────────────────────────────────
    print("\n  [ANOVA Tests]")
    try:
        from src.analytics.anova import one_way_anova, two_way_anova

        anova_ft = one_way_anova(df, "failure_type", "trust_shift")
        print(f"\n  One-way ANOVA (trust_shift ~ failure_type):")
        print(f"    F = {anova_ft.get('F', 'N/A')}, p = {anova_ft.get('p', 'N/A')}, "
              f"significant = {anova_ft.get('significant', 'N/A')}")
        results["anova_failure_type"] = anova_ft

        anova_imp = one_way_anova(df, "importance_level", "trust_shift")
        print(f"\n  One-way ANOVA (trust_shift ~ importance_level):")
        print(f"    F = {anova_imp.get('F', 'N/A')}, p = {anova_imp.get('p', 'N/A')}, "
              f"significant = {anova_imp.get('significant', 'N/A')}")
        results["anova_importance"] = anova_imp

        # TIS ANOVA
        anova_tis = one_way_anova(df, "failure_type", "tis_weighted")
        print(f"\n  One-way ANOVA (tis_weighted ~ failure_type):")
        print(f"    F = {anova_tis.get('F', 'N/A')}, p = {anova_tis.get('p', 'N/A')}, "
              f"significant = {anova_tis.get('significant', 'N/A')}")
        results["anova_tis"] = anova_tis

        # Two-way ANOVA
        two_way = two_way_anova(df)
        if two_way:
            print(f"\n  Two-way ANOVA (trust_shift ~ failure_type * importance_level):")
            if "table" in two_way:
                for key, val in two_way["table"].items():
                    print(f"    {key}: {val}")
            results["two_way_anova"] = two_way

    except Exception as e:
        print(f"  ANOVA skipped: {e}")

    # ── 4d. Effect Sizes ─────────────────────────────────────────────────
    print("\n  [Effect Sizes]")
    try:
        from src.analytics.effect_size import cohens_d, effect_size_label

        # High vs Low importance
        high_ts = df[df["importance_level"] == "high"]["trust_shift"]
        low_ts = df[df["importance_level"] == "low"]["trust_shift"]
        if len(high_ts) > 0 and len(low_ts) > 0:
            d = cohens_d(high_ts, low_ts)
            print(f"  Cohen's d (High vs Low importance): {d} ({effect_size_label(d)})")
            results["cohens_d_high_vs_low"] = {"d": d, "label": effect_size_label(d)}

        # Pairwise failure type effect sizes
        failure_types = df["failure_type"].unique()
        effect_pairs = []
        for i, ft_a in enumerate(failure_types):
            for ft_b in failure_types[i+1:]:
                g_a = df[df["failure_type"] == ft_a]["trust_shift"]
                g_b = df[df["failure_type"] == ft_b]["trust_shift"]
                if len(g_a) > 1 and len(g_b) > 1:
                    d = cohens_d(g_a, g_b)
                    effect_pairs.append({
                        "pair": f"{ft_a} vs {ft_b}",
                        "d": d,
                        "label": effect_size_label(d),
                    })
        if effect_pairs:
            print("\n  Pairwise Effect Sizes (failure types):")
            for ep in sorted(effect_pairs, key=lambda x: abs(x["d"]), reverse=True):
                print(f"    {ep['pair']}: d={ep['d']} ({ep['label']})")
            results["pairwise_effect_sizes"] = effect_pairs

    except Exception as e:
        print(f"  Effect sizes skipped: {e}")

    # ── 4e. Post-hoc Tests ───────────────────────────────────────────────
    print("\n  [Post-hoc Tests]")
    try:
        from src.analytics.significance import tukey_hsd
        tukey_result = tukey_hsd(df, "failure_type", "trust_shift")
        if not tukey_result.empty:
            print("\n  Tukey HSD (trust_shift ~ failure_type):")
            print(tukey_result.to_string())
            results["tukey_hsd"] = tukey_result
    except Exception as e:
        print(f"  Post-hoc tests skipped: {e}")

    # ── 4f. Recovery Analysis ────────────────────────────────────────────
    print("\n  [Recovery Analysis]")
    try:
        from src.analytics.recovery_analysis import (
            recovery_rate_by_type,
            recovery_rate_by_importance,
        )
        rec_by_type = recovery_rate_by_type(df)
        print("\n  Recovery Rate by Failure Type:")
        print(rec_by_type.to_string())
        results["recovery_by_type"] = rec_by_type

        rec_by_imp = recovery_rate_by_importance(df)
        print("\n  Recovery Rate by Importance Level:")
        print(rec_by_imp.to_string())
        results["recovery_by_importance"] = rec_by_imp
    except Exception as e:
        print(f"  Recovery analysis skipped: {e}")

    # ── 4g. Descriptive Statistics ───────────────────────────────────────
    print("\n  [Descriptive Statistics]")
    desc_cols = [
        "recall_score_s2", "recall_score_s3", "consistency_score",
        "trust_shift", "trust_shift_pct", "reliance_shift",
        "recovery_rate", "tis", "tis_weighted",
    ]
    available = [c for c in desc_cols if c in df.columns]
    desc = df[available].describe().round(4)
    print(desc.to_string())
    results["descriptive_stats"] = desc

    return results


def generate_plots(df: pd.DataFrame, output_dir: Path):
    """Generate publication-quality visualisation plots."""
    print("\n" + "="*70)
    print("  STEP 5: Generating Visualisations")
    print("="*70)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        print("  matplotlib not installed, skipping plots.")
        return

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
    })

    plots_dir = output_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    # ── Plot 1: TIS by Failure Type (Bar) ────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    tis_ft = df.groupby("failure_type")[["tis", "tis_weighted"]].mean().sort_values("tis_weighted", ascending=False)
    x = range(len(tis_ft))
    width = 0.35
    bars1 = ax.bar([i - width/2 for i in x], tis_ft["tis"], width, label="TIS (raw)", color="#4C72B0", alpha=0.85)
    bars2 = ax.bar([i + width/2 for i in x], tis_ft["tis_weighted"], width, label="TIS (weighted)", color="#DD8452", alpha=0.85)
    ax.set_xlabel("Failure Type")
    ax.set_ylabel("Trust Impact Score")
    ax.set_title("Trust Impact Score (TIS) by Memory Failure Type")
    ax.set_xticks(x)
    ax.set_xticklabels(tis_ft.index, rotation=30, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(plots_dir / "tis_by_failure_type.png", dpi=150)
    plt.close()
    print("  [1/6] tis_by_failure_type.png")

    # ── Plot 2: Trust Shift Distribution by Failure Type ─────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    failure_types = sorted(df["failure_type"].unique())
    data = [df[df["failure_type"] == ft]["trust_shift"].dropna() for ft in failure_types]
    bp = ax.boxplot(data, labels=failure_types, patch_artist=True)
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
    for patch, color in zip(bp["boxes"], colors[:len(failure_types)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.axhline(y=0, color="red", linestyle="--", alpha=0.5)
    ax.set_xlabel("Failure Type")
    ax.set_ylabel("Trust Shift (S3 - S1)")
    ax.set_title("Trust Shift Distribution by Memory Failure Type")
    ax.set_xticklabels(failure_types, rotation=30, ha="right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(plots_dir / "trust_shift_boxplot.png", dpi=150)
    plt.close()
    print("  [2/6] trust_shift_boxplot.png")

    # ── Plot 3: TIS Heatmap (Failure Type x Importance) ──────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    from src.analytics.tis_analysis import tis_heatmap_data
    heatmap_data = tis_heatmap_data(df)
    # Reorder columns
    col_order = [c for c in ["low", "medium", "high"] if c in heatmap_data.columns]
    heatmap_data = heatmap_data[col_order]
    im = ax.imshow(heatmap_data.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(col_order)))
    ax.set_xticklabels(col_order)
    ax.set_yticks(range(len(heatmap_data.index)))
    ax.set_yticklabels(heatmap_data.index)
    # Add text annotations
    for i in range(len(heatmap_data.index)):
        for j in range(len(col_order)):
            val = heatmap_data.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                       color="white" if val > heatmap_data.values.max() * 0.6 else "black",
                       fontsize=10, fontweight="bold")
    ax.set_xlabel("Importance Level")
    ax.set_ylabel("Failure Type")
    ax.set_title("TIS Heatmap: Failure Type x Importance Level")
    plt.colorbar(im, ax=ax, label="TIS (weighted)")
    plt.tight_layout()
    fig.savefig(plots_dir / "tis_heatmap.png", dpi=150)
    plt.close()
    print("  [3/6] tis_heatmap.png")

    # ── Plot 4: Recall Accuracy by Failure Type ──────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    recall_ft = df.groupby("failure_type")[["recall_score_s2", "recall_score_s3"]].mean().sort_values("recall_score_s2")
    x = range(len(recall_ft))
    bars1 = ax.bar([i - width/2 for i in x], recall_ft["recall_score_s2"], width, label="S2 Recall", color="#4C72B0", alpha=0.85)
    bars2 = ax.bar([i + width/2 for i in x], recall_ft["recall_score_s3"], width, label="S3 Recall", color="#DD8452", alpha=0.85)
    ax.set_xlabel("Failure Type")
    ax.set_ylabel("Recall Score")
    ax.set_title("Agent Recall Accuracy by Failure Type (S2 vs S3)")
    ax.set_xticks(x)
    ax.set_xticklabels(recall_ft.index, rotation=30, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(plots_dir / "recall_by_failure_type.png", dpi=150)
    plt.close()
    print("  [4/6] recall_by_failure_type.png")

    # ── Plot 5: Recovery Rate by Failure Type ────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    rec_ft = df.groupby("failure_type")["recovery_rate"].mean().sort_values()
    bars = ax.barh(range(len(rec_ft)), rec_ft.values, color="#55A868", alpha=0.85)
    ax.set_yticks(range(len(rec_ft)))
    ax.set_yticklabels(rec_ft.index)
    ax.set_xlabel("Mean Recovery Rate")
    ax.set_title("Trust Recovery Rate by Failure Type")
    ax.axvline(x=rec_ft.mean(), color="red", linestyle="--", alpha=0.5, label=f"Overall mean: {rec_ft.mean():.3f}")
    ax.legend()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(plots_dir / "recovery_by_failure_type.png", dpi=150)
    plt.close()
    print("  [5/6] recovery_by_failure_type.png")

    # ── Plot 6: Multi-panel Summary ──────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("MemTrust Analysis Summary (N=200)", fontsize=15, fontweight="bold")

    # Panel A: Trust shift by importance
    ax = axes[0, 0]
    ts_imp = df.groupby("importance_level")["trust_shift"].agg(["mean", "std"])
    imp_order = ["low", "medium", "high"]
    ts_imp = ts_imp.reindex([i for i in imp_order if i in ts_imp.index])
    ax.bar(range(len(ts_imp)), ts_imp["mean"], yerr=ts_imp["std"],
           color=["#55A868", "#DD8452", "#C44E52"], alpha=0.85, capsize=5)
    ax.set_xticks(range(len(ts_imp)))
    ax.set_xticklabels(ts_imp.index)
    ax.set_ylabel("Mean Trust Shift")
    ax.set_title("A) Trust Shift by Importance Level")
    ax.axhline(y=0, color="grey", linestyle="--", alpha=0.5)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: TIS distribution
    ax = axes[0, 1]
    ax.hist(df["tis_weighted"], bins=20, color="#4C72B0", alpha=0.7, edgecolor="white")
    ax.axvline(x=df["tis_weighted"].mean(), color="red", linestyle="--",
               label=f"Mean: {df['tis_weighted'].mean():.3f}")
    ax.set_xlabel("TIS (weighted)")
    ax.set_ylabel("Count")
    ax.set_title("B) Distribution of TIS Scores")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Recall vs Trust Shift scatter
    ax = axes[1, 0]
    colors_map = {"high": "#C44E52", "medium": "#DD8452", "low": "#55A868"}
    for imp, color in colors_map.items():
        mask = df["importance_level"] == imp
        if mask.any():
            ax.scatter(df.loc[mask, "recall_score_s2"], df.loc[mask, "trust_shift"],
                      alpha=0.4, color=color, label=imp, s=30)
    ax.set_xlabel("Recall Score (S2)")
    ax.set_ylabel("Trust Shift")
    ax.set_title("C) Recall Accuracy vs Trust Shift")
    ax.legend(title="Importance")
    ax.grid(alpha=0.3)

    # Panel D: Recovery vs Trust Drop
    ax = axes[1, 1]
    ax.scatter(df["trust_shift"], df["recovery_rate"], alpha=0.4, color="#8172B3", s=30)
    ax.set_xlabel("Trust Shift (S3 - S1)")
    ax.set_ylabel("Recovery Rate")
    ax.set_title("D) Trust Drop vs Recovery Rate")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(plots_dir / "summary_panels.png", dpi=150)
    plt.close()
    print("  [6/6] summary_panels.png")

    print(f"\n  All plots saved to: {plots_dir}")


def save_results(df: pd.DataFrame, stats: dict, output_dir: Path):
    """Save scored dataset and analysis summaries."""
    print("\n" + "="*70)
    print("  STEP 6: Saving Results")
    print("="*70)

    # Save scored dataset
    scored_csv = output_dir / "scored_results.csv"
    df.to_csv(scored_csv, index=False)
    print(f"  Scored dataset: {scored_csv} ({len(df)} rows)")

    # Save summary statistics as JSON
    summary = {
        "total_rows": len(df),
        "experiments": df["experiment"].unique().tolist() if "experiment" in df.columns else [],
        "failure_types": df["failure_type"].unique().tolist(),
        "importance_levels": df["importance_level"].unique().tolist(),
        "metrics": {
            "mean_recall_s2": round(df["recall_score_s2"].mean(), 4),
            "mean_recall_s3": round(df["recall_score_s3"].mean(), 4),
            "mean_consistency": round(df["consistency_score"].mean(), 4),
            "mean_trust_shift": round(df["trust_shift"].mean(), 4),
            "mean_reliance_shift": round(df["reliance_shift"].mean(), 4),
            "mean_recovery_rate": round(df["recovery_rate"].mean(), 4),
            "mean_tis": round(df["tis"].mean(), 4),
            "mean_tis_weighted": round(df["tis_weighted"].mean(), 4),
        },
    }

    # Add ANOVA results if available
    for key in ["anova_failure_type", "anova_importance", "anova_tis"]:
        if key in stats and stats[key]:
            summary[key] = stats[key]

    # Add effect size
    if "cohens_d_high_vs_low" in stats:
        summary["effect_size_high_vs_low"] = stats["cohens_d_high_vs_low"]

    summary_path = output_dir / "analysis_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  Analysis summary: {summary_path}")

    # Save per-failure-type summary
    ft_summary = df.groupby("failure_type").agg({
        "recall_score_s2": "mean",
        "recall_score_s3": "mean",
        "consistency_score": "mean",
        "trust_shift": ["mean", "std"],
        "tis": "mean",
        "tis_weighted": "mean",
        "recovery_rate": "mean",
    }).round(4)
    ft_csv = output_dir / "failure_type_summary.csv"
    ft_summary.to_csv(ft_csv)
    print(f"  Failure type summary: {ft_csv}")


def main():
    """Run the full scoring and analysis pipeline."""
    np.random.seed(42)  # Reproducibility for simulated scores

    print("\n" + "#"*70)
    print("  MemTrust: Scoring & Analysis Pipeline")
    print(f"  Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Output Directory: {SCORED_DIR}")
    print("#"*70)

    # Step 1: Load & Merge
    df = load_and_merge(EXPERIMENTS, CORPUS_PATH)

    # Step 2: Run Scorers
    df = run_scoring(df)

    # Step 3: Compute TIS
    df = compute_tis(df)

    # Step 4: Statistical Analysis
    stats = run_statistical_analysis(df)

    # Step 5: Generate Plots
    generate_plots(df, SCORED_DIR)

    # Step 6: Save
    save_results(df, stats, SCORED_DIR)

    # Final summary
    print("\n" + "#"*70)
    print("  ANALYSIS COMPLETE")
    print("#"*70)
    print(f"\n  Total rows analysed: {len(df)}")
    print(f"  Output directory: {SCORED_DIR}")
    print(f"\n  Key Findings:")
    print(f"    Mean TIS (weighted): {df['tis_weighted'].mean():.4f}")
    print(f"    Mean trust shift:    {df['trust_shift'].mean():.3f}")
    print(f"    Mean recovery rate:  {df['recovery_rate'].mean():.3f}")
    print(f"    Recall accuracy S2:  {df['recall_score_s2'].mean():.1%}")
    print(f"    Consistency rate:    {df['is_consistent'].mean():.1%}")
    print("#"*70)


if __name__ == "__main__":
    main()
