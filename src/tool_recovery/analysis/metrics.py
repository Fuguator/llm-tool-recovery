"""Metrics aggregation, recovery gain, token overhead, and statistical tests (McNemar)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from tool_recovery.analysis.taxonomy import FAILURE_LABELS, classify_trace
from tool_recovery.logging.trace_schema import TaskTrace, load_traces


def load_all_traces(runs_dir: Path) -> list[TaskTrace]:
    traces: list[TaskTrace] = []
    if not runs_dir.exists():
        return traces
    for path in sorted(runs_dir.glob("*/*.jsonl")):
        traces.extend(load_traces(path))
    return traces


def traces_to_dataframe(traces: list[TaskTrace]) -> pd.DataFrame:
    rows = []
    for t in traces:
        # Always re-classify deterministically from raw trace steps so taxonomy updates apply uniformly
        codes = classify_trace(t)
        rows.append(
            {
                "model": t.model,
                "model_family": t.model_family,
                "params_b": t.params_b,
                "strategy": t.strategy,
                "task_id": t.task_id,
                "category": t.category,
                "expected_step_count": t.expected_step_count,
                "passed": int(t.passed),
                "json_valid": int(t.json_valid) if t.json_valid is not None else np.nan,
                "schema_valid": int(t.schema_valid) if t.schema_valid is not None else np.nan,
                "tool_correct": int(t.tool_correct) if t.tool_correct is not None else np.nan,
                "steps_completed": t.steps_completed,
                "steps_expected": t.steps_expected,
                "had_initial_error": int(t.had_initial_error),
                "recovered": int(t.recovered),
                "retries_used": t.retries_used,
                "total_prompt_tokens": t.total_prompt_tokens,
                "total_completion_tokens": t.total_completion_tokens,
                "total_tokens": t.total_tokens,
                "wall_time_s": t.total_wall_time_s,
                "tokens_per_sec": t.mean_tokens_per_sec,
                "failure_codes": ",".join(codes),
                "os": t.hardware.os,
                "machine": t.hardware.machine,
            }
        )
    return pd.DataFrame(rows)


def _wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval (returned in percentage points 0-100)."""
    if n <= 0:
        return (np.nan, np.nan)
    p = successes / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2))


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, p_val * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(running_max, 5)
    return adjusted


def compute_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-(model, strategy) reliability, recovery, latency, and token overhead metrics."""
    if df.empty:
        return pd.DataFrame()

    records = []
    for (model, strategy), grp in df.groupby(["model", "strategy"], sort=False):
        n = len(grp)
        n_pass = int(grp["passed"].sum())
        sr = grp["passed"].mean() * 100.0
        ci_lo, ci_hi = _wilson_ci(n_pass, n)
        cat_sr = {
            f"sr_{cat}_pct": grp.loc[grp["category"] == cat, "passed"].mean() * 100.0
            if (grp["category"] == cat).any()
            else np.nan
            for cat in ("json", "tool", "multistep", "recovery")
        }
        init_err = grp["had_initial_error"].sum()
        rec_rate = (grp["recovered"].sum() / init_err * 100.0) if init_err > 0 else np.nan

        records.append(
            {
                "model": model,
                "model_family": grp["model_family"].iloc[0],
                "params_b": grp["params_b"].iloc[0],
                "strategy": strategy,
                "n_tasks": n,
                "overall_sr_pct": round(sr, 2),
                "overall_ci_low_pct": ci_lo,
                "overall_ci_high_pct": ci_hi,
                **{k: round(v, 2) if pd.notna(v) else np.nan for k, v in cat_sr.items()},
                "json_valid_pct": round(grp["json_valid"].mean() * 100.0, 2)
                if grp["json_valid"].notna().any()
                else np.nan,
                "schema_valid_pct": round(grp["schema_valid"].mean() * 100.0, 2)
                if grp["schema_valid"].notna().any()
                else np.nan,
                "recovery_rate_pct": round(rec_rate, 2) if pd.notna(rec_rate) else np.nan,
                "mean_retries": round(grp["retries_used"].mean(), 3),
                "p50_latency_s": round(float(np.percentile(grp["wall_time_s"], 50)), 3),
                "p95_latency_s": round(float(np.percentile(grp["wall_time_s"], 95)), 3),
                "mean_tok_s": round(grp["tokens_per_sec"].mean(), 2),
                "mean_tokens": round(grp["total_tokens"].mean(), 1),
            }
        )

    summary = pd.DataFrame(records).sort_values(["params_b", "model", "strategy"]).reset_index(drop=True)

    # Add ΔSR vs S0 and Token Overhead % vs S0
    s0_map = summary[summary["strategy"] == "S0"].set_index("model")
    delta_sr = []
    tok_overhead = []
    for _, row in summary.iterrows():
        m = row["model"]
        if m in s0_map.index:
            base_sr = s0_map.loc[m, "overall_sr_pct"]
            base_tok = s0_map.loc[m, "mean_tokens"]
            delta_sr.append(round(row["overall_sr_pct"] - base_sr, 2))
            tok_overhead.append(
                round(((row["mean_tokens"] - base_tok) / base_tok) * 100.0, 2) if base_tok > 0 else 0.0
            )
        else:
            delta_sr.append(np.nan)
            tok_overhead.append(np.nan)

    summary["delta_sr_vs_s0_pp"] = delta_sr
    summary["token_overhead_vs_s0_pct"] = tok_overhead
    return summary


def compute_failure_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Count unresolved terminal F0-F7 occurrences strictly over failed trajectories (passed == 0)."""
    if df.empty:
        return pd.DataFrame()

    rows = []
    for (model, strategy), grp in df.groupby(["model", "strategy"], sort=False):
        failed_grp = grp[grp["passed"] == 0]
        counts = {code: 0 for code in FAILURE_LABELS}
        unclassified = 0
        for cell in failed_grp["failure_codes"].fillna(""):
            parsed = [c.strip() for c in str(cell).split(",") if c.strip()]
            if not parsed:
                unclassified += 1
            for code in parsed:
                if code in counts:
                    counts[code] += 1
        rows.append(
            {
                "model": model,
                "params_b": grp["params_b"].iloc[0],
                "strategy": strategy,
                "n_failed_tasks": int(len(failed_grp)),
                "n_unclassified": int(unclassified),
                **counts,
            }
        )
    return pd.DataFrame(rows).sort_values(["params_b", "model", "strategy"]).reset_index(drop=True)


def compute_mcnemar_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Paired exact McNemar test comparing S1 vs S0, S2 vs S0, and S2 vs S1 with Holm-Bonferroni correction."""
    if df.empty:
        return pd.DataFrame()

    rows = []
    for model, grp in df.groupby("model", sort=False):
        pivot = grp.pivot_table(index="task_id", columns="strategy", values="passed", aggfunc="first")
        for base, target in [("S0", "S2"), ("S1", "S2"), ("S0", "S1")]:
            if base not in pivot.columns or target not in pivot.columns:
                continue
            paired = pivot[[base, target]].dropna()
            n01 = int(((paired[base] == 0) & (paired[target] == 1)).sum())  # target fixed base failure
            n10 = int(((paired[base] == 1) & (paired[target] == 0)).sum())  # target regressed
            discordant = n01 + n10
            p_val = float(binomtest(n01, discordant, 0.5).pvalue) if discordant > 0 else 1.0
            rows.append(
                {
                    "model": model,
                    "comparison": f"{target}_vs_{base}",
                    "n_paired": len(paired),
                    "fixed_n01": n01,
                    "regressed_n10": n10,
                    "p_value": round(p_val, 5),
                    "significant_p05": p_val < 0.05,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        adj = _holm_bonferroni(out["p_value"].tolist())
        out["p_value_holm"] = adj
        out["significant_holm_p05"] = [p < 0.05 for p in adj]
    return out


def compute_category_mcnemar_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Paired exact McNemar tests stratified by benchmark subset (json, non_json, multistep, recovery)."""
    if df.empty:
        return pd.DataFrame()

    subsets = [
        ("json", df[df["category"] == "json"]),
        ("non_json_tools", df[df["category"] != "json"]),
        ("multistep", df[df["category"] == "multistep"]),
        ("recovery", df[df["category"] == "recovery"]),
    ]
    rows = []
    for subset_name, sub in subsets:
        if sub.empty:
            continue
        for model, grp in sub.groupby("model", sort=False):
            pivot = grp.pivot_table(index="task_id", columns="strategy", values="passed", aggfunc="first")
            for base, target in [("S0", "S1"), ("S0", "S2"), ("S1", "S2")]:
                if base not in pivot.columns or target not in pivot.columns:
                    continue
                paired = pivot[[base, target]].dropna()
                n01 = int(((paired[base] == 0) & (paired[target] == 1)).sum())
                n10 = int(((paired[base] == 1) & (paired[target] == 0)).sum())
                discordant = n01 + n10
                p_val = float(binomtest(n01, discordant, 0.5).pvalue) if discordant > 0 else 1.0
                rows.append(
                    {
                        "subset": subset_name,
                        "model": model,
                        "comparison": f"{target}_vs_{base}",
                        "n_paired": len(paired),
                        "fixed_n01": n01,
                        "regressed_n10": n10,
                        "p_value": round(p_val, 5),
                        "significant_p05": p_val < 0.05,
                    }
                )
    return pd.DataFrame(rows)
