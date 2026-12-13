"""Unit tests for F1-F6 taxonomy, metrics aggregation, McNemar test, and figure generation."""

from __future__ import annotations

from pathlib import Path

from tool_recovery.analysis.metrics import (
    compute_failure_distribution,
    compute_mcnemar_tests,
    compute_summary_table,
    traces_to_dataframe,
)
from tool_recovery.analysis.plots import generate_all_figures
from tool_recovery.analysis.taxonomy import classify_trace, export_manual_validation_sheet
from tool_recovery.logging.trace_schema import (
    HardwareProfile,
    StepTrace,
    TaskTrace,
    ValidationEvent,
)


def _make_trace(
    task_id: str,
    strategy: str,
    passed: bool,
    category: str = "multistep",
    steps_expected: int = 4,
    steps_completed: int = 4,
    steps: list[StepTrace] | None = None,
    total_tokens: int = 500,
    wall_time_s: float = 2.0,
) -> TaskTrace:
    hw = HardwareProfile(os="Darwin", release="24.0", machine="arm64", ram_total_gb=16.0)
    t = TaskTrace(
        experiment_name="test",
        model="qwen2.5:7b",
        model_family="Qwen-2.5",
        params_b=7.6,
        strategy=strategy,  # type: ignore[arg-type]
        task_id=task_id,
        category=category,
        expected_step_count=steps_expected,
        hardware=hw,
        passed=passed,
        steps_completed=steps_completed,
        steps_expected=steps_expected,
        had_initial_error=not passed or strategy == "S2",
        recovered=passed and strategy == "S2",
        retries_used=1 if strategy in ("S1", "S2") else 0,
        total_prompt_tokens=int(total_tokens * 0.8),
        total_completion_tokens=int(total_tokens * 0.2),
        total_tokens=total_tokens,
        total_wall_time_s=wall_time_s,
        mean_tokens_per_sec=30.0,
        steps=steps or [],
    )
    t.auto_failure_codes = classify_trace(t)
    return t


def test_taxonomy_detects_f4_f5_f6() -> None:
    # F4: context loss at step >= 3
    t_f4 = _make_trace("multi-01", "S0", passed=False, steps_expected=5, steps_completed=3)
    assert "F4" in classify_trace(t_f4)

    # F5: repetitive retry loop
    s_dup = StepTrace(
        step_index=0,
        attempt=0,
        executed_tool="get_weather",
        executed_args={"city": "Paris"},
        validation=ValidationEvent(ok=False, error_type="tool_error", message="ambiguous"),
    )
    t_f5 = _make_trace("rec-01", "S1", passed=False, category="recovery", steps_expected=1, steps_completed=0, steps=[s_dup, s_dup])
    assert "F5" in classify_trace(t_f5)

    # F6: ignored tool error response
    s_err = StepTrace(
        step_index=0,
        attempt=0,
        executed_tool="read_file",
        executed_args={"path": "/missing.txt"},
        validation=ValidationEvent(ok=False, error_type="tool_error", message="file not found"),
    )
    s_fin = StepTrace(step_index=1, attempt=0, raw_content="The total is 42.", validation=ValidationEvent(ok=True))
    t_f6 = _make_trace("rec-04", "S0", passed=False, category="recovery", steps_expected=1, steps_completed=0, steps=[s_err, s_fin])
    assert "F6" in classify_trace(t_f6)


def test_metrics_mcnemar_and_plots(tmp_path: Path) -> None:
    traces = [
        _make_trace("multi-01", "S0", passed=False, steps_completed=2, total_tokens=400, wall_time_s=2.0),
        _make_trace("multi-02", "S0", passed=True, steps_completed=4, total_tokens=420, wall_time_s=2.2),
        _make_trace("multi-01", "S1", passed=False, steps_completed=2, total_tokens=500, wall_time_s=2.6),
        _make_trace("multi-02", "S1", passed=True, steps_completed=4, total_tokens=420, wall_time_s=2.2),
        _make_trace("multi-01", "S2", passed=True, steps_completed=4, total_tokens=520, wall_time_s=2.8),
        _make_trace("multi-02", "S2", passed=True, steps_completed=4, total_tokens=420, wall_time_s=2.2),
    ]

    df = traces_to_dataframe(traces)
    summary = compute_summary_table(df)
    failures = compute_failure_distribution(df)
    mcnemar = compute_mcnemar_tests(df)

    s2_row = summary[summary["strategy"] == "S2"].iloc[0]
    assert s2_row["overall_sr_pct"] == 100.0
    assert s2_row["delta_sr_vs_s0_pp"] == 50.0
    assert s2_row["token_overhead_vs_s0_pct"] > 0.0
    assert not mcnemar.empty
    assert "p_value_holm" in mcnemar.columns
    assert "overall_ci_low_pct" in summary.columns
    assert "n_unclassified" in failures.columns
    assert (failures["n_unclassified"] == 0).all()
    # S2 passed all tasks, so its terminal failure counts must be 0
    s2_fail = failures[failures["strategy"] == "S2"].iloc[0]
    assert s2_fail["n_failed_tasks"] == 0
    assert s2_fail["F2"] == 0
    assert s2_fail["F4"] == 0

    audit_csv = export_manual_validation_sheet(traces, tmp_path / "audit.csv", sample_size=10)
    assert audit_csv.exists()

    figs = generate_all_figures(df, summary, failures, tmp_path / "figs")
    assert len(figs) == 4
    for p in figs:
        assert p.exists()
        assert p.with_suffix(".pdf").exists()
