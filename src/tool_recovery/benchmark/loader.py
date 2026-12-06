"""Adapter for Local Agent Bench v0.1 deterministic 85-task suite and official scoring."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def ensure_lab_on_path(localagentbench_dir: Path | str = "vendor/Localagentbench") -> None:
    runner_dir = str((Path(localagentbench_dir) / "runner").resolve())
    if runner_dir not in sys.path:
        sys.path.insert(0, runner_dir)


@dataclass
class BenchmarkTask:
    id: str
    category: str  # json | tool | multistep | recovery
    prompt: str
    raw: dict[str, Any]
    expected_step_count: int = 1
    schema: dict[str, Any] | None = None
    expect: Any = None
    expect_tool: str | None = None
    expect_arg: tuple[str, str] | None = None
    steps: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    final: tuple[Any, ...] | None = None
    unordered_first: int = 0


@dataclass
class TaskScore:
    passed: bool
    json_valid: bool | None = None
    schema_valid: bool | None = None
    tool_correct: bool | None = None
    steps_completed: int = 0
    steps_expected: int = 0
    final_ok: bool | None = None
    details: dict[str, Any] = field(default_factory=dict)


def load_tasks(
    localagentbench_dir: Path | str = "vendor/Localagentbench",
    categories: list[str] | None = None,
) -> list[BenchmarkTask]:
    """Load the deterministic Local Agent Bench v0.1 tasks (default 85 tasks: json, tool, multistep, recovery)."""
    ensure_lab_on_path(localagentbench_dir)
    from lab import tasks as lab_tasks  # type: ignore

    allowed = set(categories or ["json", "tool", "multistep", "recovery"])
    raw_tasks: list[dict[str, Any]] = []
    if "json" in allowed:
        raw_tasks.extend(lab_tasks.json_tasks())
    if "tool" in allowed:
        raw_tasks.extend(lab_tasks.tool_tasks())
    if "multistep" in allowed:
        raw_tasks.extend(lab_tasks.multistep_tasks())
    if "recovery" in allowed:
        raw_tasks.extend(lab_tasks.recovery_tasks())

    out: list[BenchmarkTask] = []
    for t in raw_tasks:
        cat = t["category"]
        if cat == "multistep":
            step_cnt = len(t.get("steps", []))
        elif cat == "json":
            step_cnt = 0
        else:
            step_cnt = 1
        out.append(
            BenchmarkTask(
                id=t["id"],
                category=cat,
                prompt=t["prompt"],
                raw=t,
                expected_step_count=step_cnt,
                schema=t.get("schema"),
                expect=t.get("expect"),
                expect_tool=t.get("expect_tool"),
                expect_arg=t.get("expect_arg"),
                steps=list(t.get("steps", [])),
                final=t.get("final"),
                unordered_first=int(t.get("unordered_first", 0)),
            )
        )
    return out


def score_task(
    task: BenchmarkTask,
    final_answer: str,
    tool_calls_trace: list[dict[str, Any]],
    world: Any,
    localagentbench_dir: Path | str = "vendor/Localagentbench",
) -> TaskScore:
    """Score a completed task using Local Agent Bench's official deterministic rules."""
    ensure_lab_on_path(localagentbench_dir)
    from lab import scoring as lab_scoring  # type: ignore

    cat = task.category

    if cat == "json":
        ok_json, parsed = lab_scoring.strict_json(final_answer)
        ok_schema = bool(ok_json and task.schema and lab_scoring.validate(parsed, task.schema))
        ok_expect = True
        if ok_schema and isinstance(task.expect, dict):
            for k, v in task.expect.items():
                actual = parsed.get(k)
                if isinstance(v, str):
                    if str(actual).lower() != v.lower():
                        ok_expect = False
                elif actual != v:
                    ok_expect = False
        passed = bool(ok_json and ok_schema and ok_expect)
        return TaskScore(
            passed=passed,
            json_valid=ok_json,
            schema_valid=ok_schema,
            final_ok=ok_expect,
            details={"parsed": parsed if ok_json else None},
        )

    if cat == "tool":
        valid_calls = [c for c in tool_calls_trace if "error" not in (c.get("result") or {})]
        first = valid_calls[0] if valid_calls else (tool_calls_trace[0] if tool_calls_trace else None)
        tool_ok = False
        if first and first.get("name") == task.expect_tool:
            if task.expect_arg:
                k, v = task.expect_arg
                tool_ok = lab_scoring.arg_match(first.get("args") or {}, {k: v})
            else:
                tool_ok = True
        return TaskScore(
            passed=tool_ok,
            tool_correct=tool_ok,
            steps_completed=1 if tool_ok else 0,
            steps_expected=1,
            final_ok=tool_ok,
        )

    if cat == "multistep":
        ok_steps = lab_scoring.steps_ok(tool_calls_trace, task.steps, task.unordered_first)
        ok_final = lab_scoring.check_final(task.final, final_answer, tool_calls_trace, world) if task.final else True
        completed = _count_matched_steps(tool_calls_trace, task.steps, task.unordered_first, lab_scoring)
        return TaskScore(
            passed=bool(ok_steps and ok_final),
            tool_correct=ok_steps,
            steps_completed=completed,
            steps_expected=len(task.steps),
            final_ok=ok_final,
        )

    if cat == "recovery":
        exp_name, exp_args = task.expect
        ok_step = lab_scoring.steps_ok(tool_calls_trace, [(exp_name, exp_args)], 0)
        ok_final = lab_scoring.check_final(task.final, final_answer, tool_calls_trace, world) if task.final else True
        return TaskScore(
            passed=bool(ok_step and ok_final),
            tool_correct=ok_step,
            steps_completed=1 if ok_step else 0,
            steps_expected=1,
            final_ok=ok_final,
        )

    raise ValueError(f"Unsupported task category: {cat}")


def _count_matched_steps(
    trace: list[dict[str, Any]],
    steps: list[tuple[str, dict[str, Any]]],
    unordered_first: int,
    lab_scoring: Any,
) -> int:
    calls = [c for c in trace if "error" not in (c.get("result") or {})]
    matched = 0
    remaining = steps
    if unordered_first:
        for name, exp in steps[:unordered_first]:
            if any(c.get("name") == name and lab_scoring.arg_match(c.get("args") or {}, exp) for c in calls):
                matched += 1
        remaining = steps[unordered_first:]
    idx = 0
    for c in calls:
        if idx < len(remaining) and c.get("name") == remaining[idx][0] and lab_scoring.arg_match(c.get("args") or {}, remaining[idx][1]):
            idx += 1
            matched += 1
    return matched
