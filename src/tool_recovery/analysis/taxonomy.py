"""6-class failure taxonomy (F1-F6) classifier and manual validation audit exporter."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

from tool_recovery.logging.trace_schema import FailureCode, TaskTrace
from tool_recovery.recovery.validator import canonical_call_key

FAILURE_LABELS: dict[FailureCode, str] = {
    "F0": "Unstructured Tool Emission",
    "F1": "JSON Syntax Error",
    "F2": "Schema / Type Violation",
    "F3": "Hallucinated Tool Name",
    "F4": "Context Loss (Step >= 3)",
    "F5": "Repetitive Retry Loop",
    "F6": "Ignored Tool Error",
    "F7": "Semantic / Early-Step Failure",
}


def classify_trace(trace: TaskTrace) -> list[FailureCode]:
    """Deterministically assign F0-F7 failure codes observed in a TaskTrace."""
    codes: set[FailureCode] = set()

    # If all expected tool steps completed in a tool-requiring task, any terminal failure
    # occurred during final-answer synthesis (F7), not an unresolved intermediate F0-F6 fault.
    if (
        not trace.passed
        and trace.category in ("tool", "multistep", "recovery")
        and trace.steps_expected > 0
        and trace.steps_completed >= trace.steps_expected
    ):
        return ["F7"]

    # F0: Unstructured / prose-only tool emission (zero native tool calls on a tool-requiring task)
    if (
        not trace.passed
        and trace.category in ("tool", "multistep", "recovery")
        and trace.steps_completed == 0
        and not any(s.raw_tool_calls or s.executed_tool for s in trace.steps)
    ):
        codes.add("F0")

    # Direct step-level validation events (F1, F2, F3, F5)
    failed_call_counts: dict[str, int] = {}
    tool_error_indices: list[tuple[int, str]] = []

    for idx, step in enumerate(trace.steps):
        val = step.validation
        if val and not val.ok:
            if val.failure_code in ("F1", "F2", "F3", "F5"):
                codes.add(val.failure_code)
            if step.executed_tool:
                key = canonical_call_key(step.executed_tool, step.executed_args)
                failed_call_counts[key] = failed_call_counts.get(key, 0) + 1
                if failed_call_counts[key] >= 2:
                    codes.add("F5")
            if val.error_type == "tool_error" and step.executed_tool:
                tool_error_indices.append((idx, step.executed_tool))

    # Strict JSON category fallback checks
    if trace.category == "json":
        if trace.json_valid is False:
            codes.add("F1")
        elif trace.json_valid is True and trace.schema_valid is False:
            codes.add("F2")

    # F4: Context loss at step t >= 3 in multi-step chains
    if (
        trace.category == "multistep"
        and not trace.passed
        and trace.steps_expected >= 3
        and trace.steps_completed >= 2
        and not (codes & {"F0", "F1", "F2", "F3"})
    ):
        codes.add("F4")

    # F6: Ignored tool error response (tool returned error, task failed, and model either
    # proceeded to final answer or switched away without ever succeeding on that tool)
    if not trace.passed and tool_error_indices:
        for err_idx, err_tool in tool_error_indices:
            later_steps = trace.steps[err_idx + 1 :]
            succeeded_later = any(
                s.executed_tool == err_tool and s.validation and s.validation.ok
                for s in later_steps
            )
            retried_same_tool = any(s.executed_tool == err_tool for s in later_steps)
            if not succeeded_later and not retried_same_tool:
                codes.add("F6")
                break

    # F7: Semantic or early-step execution failure (failed task with no structural F0-F6 fault)
    if not trace.passed and not codes:
        codes.add("F7")

    return sorted(codes)


def export_manual_validation_sheet(
    traces: list[TaskTrace],
    output_csv: Path,
    sample_size: int = 50,
    seed: int = 42,
) -> Path:
    """Export a stratified sample of 40-50 failed traces for human expert validation (Day 2)."""
    failed = [t for t in traces if not t.passed]
    rng = random.Random(seed)

    # Stratify by model so every model is represented evenly
    by_model: dict[str, list[TaskTrace]] = {}
    for t in failed:
        by_model.setdefault(t.model, []).append(t)

    selected: list[TaskTrace] = []
    if by_model:
        per_model = max(1, sample_size // len(by_model))
        for model in sorted(by_model):
            pool = list(by_model[model])
            rng.shuffle(pool)
            selected.extend(pool[:per_model])
        if len(selected) < sample_size:
            picked_keys = {(t.model, t.strategy, t.task_id) for t in selected}
            remainder = [t for t in failed if (t.model, t.strategy, t.task_id) not in picked_keys]
            rng.shuffle(remainder)
            selected.extend(remainder[: sample_size - len(selected)])

    rows = []
    for t in selected[:sample_size]:
        compact_steps = [
            {
                "step": s.step_index,
                "attempt": s.attempt,
                "tool": s.executed_tool,
                "args": s.executed_args,
                "err": s.validation.message if (s.validation and not s.validation.ok) else None,
            }
            for s in t.steps
        ]
        rows.append(
            {
                "model": t.model,
                "strategy": t.strategy,
                "task_id": t.task_id,
                "category": t.category,
                "steps_completed": t.steps_completed,
                "steps_expected": t.steps_expected,
                "auto_codes": ",".join(t.auto_failure_codes or classify_trace(t)),
                "human_codes": "",
                "agreement_notes": "",
                "trace_preview": json.dumps(compact_steps, ensure_ascii=False)[:800],
                "final_answer_preview": (t.final_answer or "")[:300],
            }
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    return output_csv
