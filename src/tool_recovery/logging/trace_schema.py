"""Pydantic schemas for reproducible JSONL execution traces."""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import psutil
from pydantic import BaseModel, Field


FailureCode = Literal["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7"]


class HardwareProfile(BaseModel):
    os: str
    release: str
    machine: str
    ram_total_gb: float

    @classmethod
    def detect(cls) -> "HardwareProfile":
        return cls(
            os=platform.system(),
            release=platform.release(),
            machine=platform.machine(),
            ram_total_gb=round(psutil.virtual_memory().total / (1024**3), 1),
        )


class ValidationEvent(BaseModel):
    ok: bool
    error_type: str | None = None  # json_syntax | unknown_tool | schema_violation | tool_error | retry_loop
    message: str | None = None
    failure_code: FailureCode | None = None


class StepTrace(BaseModel):
    step_index: int
    attempt: int  # 0 = primary attempt, 1..k = retry attempts
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_time_s: float = 0.0
    eval_duration_s: float = 0.0
    tokens_per_sec: float = 0.0
    raw_content: str = ""
    raw_tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    executed_tool: str | None = None
    executed_args: dict[str, Any] | None = None
    tool_result: dict[str, Any] | None = None
    validation: ValidationEvent | None = None
    recovery_prompt_sent: str | None = None


class TaskTrace(BaseModel):
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    experiment_name: str
    model: str
    model_family: str
    params_b: float
    strategy: Literal["S0", "S1", "S2"]
    task_id: str
    category: str
    expected_step_count: int
    hardware: HardwareProfile
    passed: bool
    json_valid: bool | None = None
    schema_valid: bool | None = None
    tool_correct: bool | None = None
    steps_completed: int = 0
    steps_expected: int = 0
    final_ok: bool | None = None
    final_answer: str = ""
    had_initial_error: bool = False
    recovered: bool = False
    retries_used: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_wall_time_s: float = 0.0
    mean_tokens_per_sec: float = 0.0
    auto_failure_codes: list[FailureCode] = Field(default_factory=list)
    steps: list[StepTrace] = Field(default_factory=list)
    runtime_error: str | None = None


def append_trace(path: Path, trace: TaskTrace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(trace.model_dump_json() + "\n")


def load_traces(path: Path) -> list[TaskTrace]:
    if not path.exists():
        return []
    traces: list[TaskTrace] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            traces.append(TaskTrace.model_validate(json.loads(line)))
    return traces


def load_completed_task_ids(path: Path) -> set[str]:
    return {t.task_id for t in load_traces(path)}
