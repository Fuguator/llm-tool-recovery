"""Publication-ready (300 DPI PNG + vector PDF) figure generator for RQ1-RQ3."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from tool_recovery.analysis.taxonomy import FAILURE_LABELS

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
STRATEGY_PALETTE = {"S0": "#7f8c8d", "S1": "#e67e22", "S2": "#1f77b4"}


def _save_fig(fig: plt.Figure, out_stem: Path) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_strategy_accuracy_matrix(summary_df: pd.DataFrame, figures_dir: Path) -> Path:
    """Figure 1: Overall Success Rate across S0, S1, S2 for all models."""
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    order = summary_df.drop_duplicates("model").sort_values("params_b")["model"].tolist()
    sns.barplot(
        data=summary_df,
        x="model",
        y="overall_sr_pct",
        hue="strategy",
        order=order,
        hue_order=[s for s in ("S0", "S1", "S2") if s in summary_df["strategy"].unique()],
        palette=STRATEGY_PALETTE,
        ax=ax,
    )
    ax.set_title("Task Success Rate by Model and Recovery Strategy (S0 / S1 / S2)")
    ax.set_xlabel("Model (Q4_K_M, temperature=0)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 105)
    ax.legend(title="Strategy", frameon=True)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f", fontsize=8, padding=2)
    out = figures_dir / "fig1_strategy_accuracy_matrix"
    _save_fig(fig, out)
    return out.with_suffix(".png")


def plot_failure_taxonomy_reduction(failure_df: pd.DataFrame, figures_dir: Path) -> Path:
    """Figure 2: Unresolved terminal failure counts across F0-F7 before (S0) vs after (S2)."""
    codes = [c for c in FAILURE_LABELS.keys() if c in failure_df.columns]
    subset = failure_df[failure_df["strategy"].isin(["S0", "S2"])]
    agg = subset.groupby("strategy")[codes].sum().T
    agg["label"] = [f"{c}: {FAILURE_LABELS[c]}" for c in agg.index]

    melted = agg.melt(id_vars="label", var_name="strategy", value_name="count")
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.barplot(
        data=melted,
        y="label",
        x="count",
        hue="strategy",
        hue_order=[s for s in ("S0", "S2") if s in melted["strategy"].unique()],
        palette=STRATEGY_PALETTE,
        ax=ax,
    )
    ax.set_title("Unresolved Terminal Failure Modes (F0–F7): Baseline (S0) vs. Schema-Guided Recovery (S2)")
    ax.set_xlabel("Unresolved Failure Instances Across Failed Trajectories (All Models)")
    ax.set_ylabel("")
    ax.legend(title="Strategy", frameon=True)
    out = figures_dir / "fig2_failure_taxonomy_reduction"
    _save_fig(fig, out)
    return out.with_suffix(".png")


def plot_pareto_reliability_cost(summary_df: pd.DataFrame, figures_dir: Path) -> Path:
    """Figure 3: Reliability-to-Cost Pareto frontier (Success Rate vs. p50 Latency & Token Overhead)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Left: SR vs p50 Latency
    ax = axes[0]
    for strat, grp in summary_df.groupby("strategy"):
        ax.scatter(
            grp["p50_latency_s"],
            grp["overall_sr_pct"],
            s=grp["params_b"] * 18 + 40,
            label=strat,
            color=STRATEGY_PALETTE.get(strat, "#333333"),
            alpha=0.85,
            edgecolors="black",
            linewidths=0.6,
        )
        for _, r in grp.iterrows():
            ax.annotate(
                f"{r['model']}\n({strat})",
                (r["p50_latency_s"], r["overall_sr_pct"]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7.5,
            )
    ax.set_title("Reliability vs. Median Task Latency (p50)")
    ax.set_xlabel("p50 Latency (s / task)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 105)
    ax.legend(title="Strategy")

    # Right: ΔSR vs Token Overhead % for S1 & S2
    ax2 = axes[1]
    rec_df = summary_df[summary_df["strategy"].isin(["S1", "S2"])]
    for strat, grp in rec_df.groupby("strategy"):
        ax2.scatter(
            grp["token_overhead_vs_s0_pct"],
            grp["delta_sr_vs_s0_pp"],
            s=grp["params_b"] * 18 + 40,
            label=strat,
            color=STRATEGY_PALETTE.get(strat, "#333333"),
            alpha=0.85,
            edgecolors="black",
            linewidths=0.6,
        )
        for _, r in grp.iterrows():
            ax2.annotate(
                r["model"],
                (r["token_overhead_vs_s0_pct"], r["delta_sr_vs_s0_pp"]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7.5,
            )
    ax2.axhline(0, color="gray", linestyle="--", linewidth=0.9)
    ax2.set_title("Recovery Gain (ΔSR) vs. Token Overhead (%)")
    ax2.set_xlabel("Token Overhead vs. S0 (%)")
    ax2.set_ylabel("ΔSR vs. S0 (percentage points)")
    ax2.legend(title="Strategy")

    out = figures_dir / "fig3_pareto_reliability_cost"
    _save_fig(fig, out)
    return out.with_suffix(".png")


def plot_step_depth_decay(per_task_df: pd.DataFrame, figures_dir: Path) -> Path:
    """Figure 4: Accuracy decay across tool-chain depth (1 to 6 dependent steps)."""
    tool_df = per_task_df[per_task_df["expected_step_count"] >= 1].copy()
    if tool_df.empty:
        return figures_dir / "fig4_step_depth_decay.png"

    agg = (
        tool_df.groupby(["strategy", "expected_step_count"], as_index=False)["passed"]
        .mean()
        .assign(sr_pct=lambda d: d["passed"] * 100.0)
    )

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    for strat in ("S0", "S1", "S2"):
        sub = agg[agg["strategy"] == strat].sort_values("expected_step_count")
        if sub.empty:
            continue
        ax.plot(
            sub["expected_step_count"],
            sub["sr_pct"],
            marker="o",
            linewidth=2.2,
            label=strat,
            color=STRATEGY_PALETTE[strat],
        )

    ax.set_title("Accuracy Decay Across Tool-Calling Chain Depth (Steps 1–6)")
    ax.set_xlabel("Required Tool-Calling Steps")
    ax.set_ylabel("Success Rate (%)")
    ax.set_xticks(sorted(tool_df["expected_step_count"].unique()))
    ax.set_ylim(0, 105)
    ax.legend(title="Strategy", frameon=True)

    out = figures_dir / "fig4_step_depth_decay"
    _save_fig(fig, out)
    return out.with_suffix(".png")


def generate_all_figures(
    per_task_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    failure_df: pd.DataFrame,
    figures_dir: Path,
) -> list[Path]:
    paths: list[Path] = []
    if not summary_df.empty:
        paths.append(plot_strategy_accuracy_matrix(summary_df, figures_dir))
        paths.append(plot_pareto_reliability_cost(summary_df, figures_dir))
    if not failure_df.empty:
        paths.append(plot_failure_taxonomy_reduction(failure_df, figures_dir))
    if not per_task_df.empty:
        paths.append(plot_step_depth_decay(per_task_df, figures_dir))
    return paths
