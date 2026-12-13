"""CLI entrypoints for analysis (tr-analyze) and figure generation (tr-plot)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tool_recovery.analysis.metrics import (
    compute_category_mcnemar_tests,
    compute_failure_distribution,
    compute_mcnemar_tests,
    compute_summary_table,
    load_all_traces,
    traces_to_dataframe,
)
from tool_recovery.analysis.plots import generate_all_figures
from tool_recovery.analysis.taxonomy import export_manual_validation_sheet
from tool_recovery.config import load_config


def main_analyze(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tr-analyze", description="Aggregate JSONL traces into CSV tables and audit sheet.")
    p.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    p.add_argument("--audit-sample", type=int, default=50)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    traces = load_all_traces(cfg.paths.runs_dir)
    if not traces:
        print(f"No JSONL traces found under {cfg.paths.runs_dir}")
        return 1

    cfg.paths.data_dir.mkdir(parents=True, exist_ok=True)
    per_task_df = traces_to_dataframe(traces)
    summary_df = compute_summary_table(per_task_df)
    failure_df = compute_failure_distribution(per_task_df)
    mcnemar_df = compute_mcnemar_tests(per_task_df)
    cat_mcnemar_df = compute_category_mcnemar_tests(per_task_df)

    per_task_df.to_csv(cfg.paths.data_dir / "per_task_results.csv", index=False)
    summary_df.to_csv(cfg.paths.data_dir / "summary_metrics.csv", index=False)
    failure_df.to_csv(cfg.paths.data_dir / "failure_distribution.csv", index=False)
    mcnemar_df.to_csv(cfg.paths.data_dir / "statistical_tests.csv", index=False)
    cat_mcnemar_df.to_csv(cfg.paths.data_dir / "statistical_tests_by_category.csv", index=False)
    export_manual_validation_sheet(
        traces,
        cfg.paths.data_dir / "manual_validation_sheet.csv",
        sample_size=args.audit_sample,
        seed=cfg.experiment.seed,
    )

    print(f"Analyzed {len(traces)} traces -> {cfg.paths.data_dir}/")
    print(summary_df[["model", "strategy", "overall_sr_pct", "delta_sr_vs_s0_pp", "p50_latency_s", "token_overhead_vs_s0_pct"]].to_string(index=False))
    return 0


def main_plot(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tr-plot", description="Generate 4 publication-ready figures from aggregated CSVs.")
    p.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    per_task_path = cfg.paths.data_dir / "per_task_results.csv"
    summary_path = cfg.paths.data_dir / "summary_metrics.csv"
    failure_path = cfg.paths.data_dir / "failure_distribution.csv"

    if not summary_path.exists():
        print("CSV data not found. Run 'tr-analyze' first.")
        return 1

    per_task_df = pd.read_csv(per_task_path)
    summary_df = pd.read_csv(summary_path)
    failure_df = pd.read_csv(failure_path)

    paths = generate_all_figures(per_task_df, summary_df, failure_df, cfg.paths.figures_dir)
    for fig_path in paths:
        print(f"Generated {fig_path} (+ .pdf)")
    return 0
