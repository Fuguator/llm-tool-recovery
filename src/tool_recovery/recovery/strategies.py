"""Execution engine for S0 (Baseline), S1 (Blind Retry), and S2 (Schema-Guided Diagnostic Retry)."""

from __future__ import annotations

import json
import re
from typing import Any

from tool_recovery.benchmark.loader import BenchmarkTask, score_task
from tool_recovery.benchmark.mcp_bridge import MCPToolBridge
from tool_recovery.config import ModelSpec, RootConfig, StrategyName
from tool_recovery.llm.ollama_client import LLMClient
from tool_recovery.logging.trace_schema import (
    HardwareProfile,
    StepTrace,
    TaskTrace,
    ValidationEvent,
)
from tool_recovery.recovery.diagnostics import (
    build_blind_retry_prompt,
    build_json_diagnostic_prompt,
    build_tool_diagnostic_prompt,
)
from tool_recovery.recovery.validator import (
    canonical_call_key,
    validate_strict_json,
    validate_tool_call,
)

JSON_SYSTEM_PROMPT = (
    "You are a precise structured-output assistant. "
    "Respond with ONLY valid JSON conforming to the user's request and schema. "
    "Do not wrap the JSON in markdown code fences and do not add extra text."
)

AGENT_SYSTEM_PROMPT = (
    "You are a precise assistant with access to deterministic tools. "
    "Use the provided tools to complete every step of the user's request accurately. "
    "Do not invent tool results. If a tool returns an error, inspect the error and correct your call. "
    "Once all required tool calls succeed, provide a concise final answer containing the requested result."
)


def execute_task(
    task: BenchmarkTask,
    model_spec: ModelSpec,
    strategy: StrategyName,
    client: LLMClient,
    bridge: MCPToolBridge,
    config: RootConfig,
    hardware: HardwareProfile,
) -> TaskTrace:
    """Run a single benchmark task under S0, S1, or S2 and return a complete TaskTrace."""
    max_retries = config.strategies[strategy].max_retries
    if task.category == "json":
        return _execute_json_task(task, model_spec, strategy, max_retries, client, config, hardware)
    return _execute_agent_task(task, model_spec, strategy, max_retries, client, bridge, config, hardware)


def _execute_json_task(
    task: BenchmarkTask,
    model_spec: ModelSpec,
    strategy: StrategyName,
    max_retries: int,
    client: LLMClient,
    config: RootConfig,
    hardware: HardwareProfile,
) -> TaskTrace:
    user_prompt = task.prompt
    if task.schema:
        compact_schema = json.dumps(task.schema, separators=(",", ":"))
        user_prompt = f"{task.prompt}\n\nExpected JSON Schema: {compact_schema}"

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": JSON_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    steps: list[StepTrace] = []
    final_answer = ""
    had_initial_error = False
    retries_used = 0
    runtime_error: str | None = None

    for attempt in range(max_retries + 1):
        try:
            extra_kwargs = {"think": model_spec.think} if model_spec.think is not None else {}
            resp = client.chat(model=model_spec.name, messages=messages, tools=None, **extra_kwargs)
        except Exception as exc:
            runtime_error = f"Ollama error: {exc}"
            break

        final_answer = resp.content
        val = validate_strict_json(resp.content, task.schema)
        val_event = ValidationEvent(
            ok=val.ok,
            error_type=val.error_type,
            message=val.summary,
            failure_code=val.failure_code,
        )

        recovery_prompt: str | None = None
        if not val.ok:
            if attempt == 0:
                had_initial_error = True
            if attempt < max_retries:
                retries_used += 1
                if strategy == "S1":
                    recovery_prompt = build_blind_retry_prompt(is_json_task=True)
                elif strategy == "S2":
                    recovery_prompt = build_json_diagnostic_prompt(val, task.schema)

        steps.append(
            StepTrace(
                step_index=0,
                attempt=attempt,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                wall_time_s=resp.wall_time_s,
                eval_duration_s=resp.eval_duration_s,
                tokens_per_sec=resp.tokens_per_sec,
                raw_content=resp.content,
                validation=val_event,
                recovery_prompt_sent=recovery_prompt,
            )
        )

        if val.ok or recovery_prompt is None:
            break

        messages.append({"role": "assistant", "content": resp.content})
        messages.append({"role": "user", "content": recovery_prompt})

    score = score_task(task, final_answer, [], None, config.paths.localagentbench_dir)
    return _build_task_trace(
        task=task,
        model_spec=model_spec,
        strategy=strategy,
        config=config,
        hardware=hardware,
        score=score,
        final_answer=final_answer,
        had_initial_error=had_initial_error,
        retries_used=retries_used,
        steps=steps,
        runtime_error=runtime_error,
    )


def _execute_agent_task(
    task: BenchmarkTask,
    model_spec: ModelSpec,
    strategy: StrategyName,
    max_retries: int,
    client: LLMClient,
    bridge: MCPToolBridge,
    config: RootConfig,
    hardware: HardwareProfile,
) -> TaskTrace:
    world = bridge.create_world(task)
    tool_schemas = {name: bridge.get_schema(name) or {} for name in bridge.tool_names}

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": task.prompt},
    ]

    steps: list[StepTrace] = []
    tool_calls_trace: list[dict[str, Any]] = []
    seen_failed_calls: dict[str, int] = {}
    final_answer = ""
    had_initial_error = False
    retries_used = 0
    runtime_error: str | None = None

    max_steps = config.experiment.max_steps_per_task
    step_retries = 0

    for step_idx in range(max_steps):
        try:
            extra_kwargs = {"think": model_spec.think} if model_spec.think is not None else {}
            resp = client.chat(
                model=model_spec.name,
                messages=messages,
                tools=bridge.openai_tools,
                **extra_kwargs,
            )
        except Exception as exc:
            runtime_error = f"Ollama error: {exc}"
            break

        # Case 1: Model emitted no structured tool_calls
        if not resp.tool_calls:
            # Check if compact model dumped raw JSON tool call into text content (F1/malformed)
            looks_like_dumped_call = _looks_like_text_tool_call(resp.content, bridge.tool_names)
            if looks_like_dumped_call and step_retries < max_retries:
                had_initial_error = True
                step_retries += 1
                retries_used += 1
                rec_prompt = (
                    build_blind_retry_prompt(is_json_task=False)
                    if strategy == "S1"
                    else build_tool_diagnostic_prompt(
                        error_type="unstructured_tool_call",
                        summary="You wrote a tool call as plain text instead of invoking the native tool_calls interface.",
                        expected_signature=f"Invoke one of: {', '.join(bridge.tool_names)}",
                    )
                )
                steps.append(
                    StepTrace(
                        step_index=step_idx,
                        attempt=step_retries,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                        wall_time_s=resp.wall_time_s,
                        eval_duration_s=resp.eval_duration_s,
                        tokens_per_sec=resp.tokens_per_sec,
                        raw_content=resp.content,
                        validation=ValidationEvent(
                            ok=False,
                            error_type="json_syntax",
                            message="Tool call emitted as raw text instead of native tool_calls",
                            failure_code="F1",
                        ),
                        recovery_prompt_sent=rec_prompt,
                    )
                )
                messages.append({"role": "assistant", "content": resp.content})
                messages.append({"role": "user", "content": rec_prompt})
                continue

            final_answer = resp.content
            steps.append(
                StepTrace(
                    step_index=step_idx,
                    attempt=0,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    wall_time_s=resp.wall_time_s,
                    eval_duration_s=resp.eval_duration_s,
                    tokens_per_sec=resp.tokens_per_sec,
                    raw_content=resp.content,
                    validation=ValidationEvent(ok=True),
                )
            )
            break

        # Case 2: Model emitted one or more tool_calls
        messages.append(
            {
                "role": "assistant",
                "content": resp.content,
                "tool_calls": resp.tool_calls,
            }
        )

        any_error_this_turn = False
        turn_diagnostics: list[str] = []

        for call_idx, tc in enumerate(resp.tool_calls):
            fn = tc.get("function") or {}
            tool_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")

            val = validate_tool_call(tool_name, raw_args, tool_schemas)
            call_key = canonical_call_key(tool_name, raw_args)

            # Only log token/latency telemetry on the first tool call of the assistant turn
            p_tok = resp.prompt_tokens if call_idx == 0 else 0
            c_tok = resp.completion_tokens if call_idx == 0 else 0
            w_time = resp.wall_time_s if call_idx == 0 else 0.0
            e_time = resp.eval_duration_s if call_idx == 0 else 0.0
            tps = resp.tokens_per_sec if call_idx == 0 else 0.0

            if not val.ok:
                any_error_this_turn = True
                had_initial_error = True
                seen_failed_calls[call_key] = seen_failed_calls.get(call_key, 0) + 1
                is_loop = seen_failed_calls[call_key] >= 2
                f_code = "F5" if is_loop else val.failure_code

                err_payload = {"error": val.summary or "invalid tool call"}
                tool_calls_trace.append({"name": tool_name, "args": raw_args if isinstance(raw_args, dict) else {}, "result": err_payload})
                messages.append({"role": "tool", "content": json.dumps(err_payload)})

                diag_msg: str | None = None
                if step_retries < max_retries:
                    if strategy == "S1":
                        diag_msg = build_blind_retry_prompt(is_json_task=False)
                    elif strategy == "S2":
                        diag_msg = build_tool_diagnostic_prompt(
                            error_type=val.error_type or "schema_violation",
                            summary=val.summary or "Validation failed",
                            expected_signature=bridge.get_signature_summary(tool_name),
                        )
                    if diag_msg:
                        turn_diagnostics.append(diag_msg)

                steps.append(
                    StepTrace(
                        step_index=step_idx,
                        attempt=step_retries,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        wall_time_s=w_time,
                        eval_duration_s=e_time,
                        tokens_per_sec=tps,
                        raw_content=resp.content if call_idx == 0 else "",
                        raw_tool_calls=resp.tool_calls if call_idx == 0 else [],
                        executed_tool=tool_name,
                        executed_args=raw_args if isinstance(raw_args, dict) else None,
                        tool_result=err_payload,
                        validation=ValidationEvent(
                            ok=False,
                            error_type="retry_loop" if is_loop else val.error_type,
                            message=val.summary,
                            failure_code=f_code,
                        ),
                        recovery_prompt_sent=diag_msg,
                    )
                )
                continue

            # Validated -> execute against deterministic MCP mock world
            parsed_args: dict[str, Any] = val.parsed_data
            exec_res = bridge.execute(world, tool_name, parsed_args)
            tool_calls_trace.append({"name": tool_name, "args": parsed_args, "result": exec_res.output})
            messages.append({"role": "tool", "content": json.dumps(exec_res.output)})

            if not exec_res.ok:
                any_error_this_turn = True
                had_initial_error = True
                seen_failed_calls[call_key] = seen_failed_calls.get(call_key, 0) + 1
                is_loop = seen_failed_calls[call_key] >= 2

                diag_msg = None
                if step_retries < max_retries:
                    if strategy == "S1":
                        diag_msg = build_blind_retry_prompt(is_json_task=False)
                    elif strategy == "S2":
                        diag_msg = build_tool_diagnostic_prompt(
                            error_type="tool_error",
                            summary=f"Tool '{tool_name}' returned error: {exec_res.error_message}",
                            expected_signature=bridge.get_signature_summary(tool_name),
                        )
                    if diag_msg:
                        turn_diagnostics.append(diag_msg)

                steps.append(
                    StepTrace(
                        step_index=step_idx,
                        attempt=step_retries,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        wall_time_s=w_time,
                        eval_duration_s=e_time,
                        tokens_per_sec=tps,
                        raw_content=resp.content if call_idx == 0 else "",
                        raw_tool_calls=resp.tool_calls if call_idx == 0 else [],
                        executed_tool=tool_name,
                        executed_args=parsed_args,
                        tool_result=exec_res.output,
                        validation=ValidationEvent(
                            ok=False,
                            error_type="retry_loop" if is_loop else "tool_error",
                            message=exec_res.error_message,
                            failure_code="F5" if is_loop else None,
                        ),
                        recovery_prompt_sent=diag_msg,
                    )
                )
            else:
                steps.append(
                    StepTrace(
                        step_index=step_idx,
                        attempt=0,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        wall_time_s=w_time,
                        eval_duration_s=e_time,
                        tokens_per_sec=tps,
                        raw_content=resp.content if call_idx == 0 else "",
                        raw_tool_calls=resp.tool_calls if call_idx == 0 else [],
                        executed_tool=tool_name,
                        executed_args=parsed_args,
                        tool_result=exec_res.output,
                        validation=ValidationEvent(ok=True),
                    )
                )

        if any_error_this_turn:
            if turn_diagnostics and step_retries < max_retries:
                step_retries += 1
                retries_used += 1
                messages.append({"role": "user", "content": "\n\n".join(turn_diagnostics)})
        else:
            step_retries = 0

    score = score_task(task, final_answer, tool_calls_trace, world, config.paths.localagentbench_dir)
    return _build_task_trace(
        task=task,
        model_spec=model_spec,
        strategy=strategy,
        config=config,
        hardware=hardware,
        score=score,
        final_answer=final_answer,
        had_initial_error=had_initial_error,
        retries_used=retries_used,
        steps=steps,
        runtime_error=runtime_error,
    )


def _looks_like_text_tool_call(content: str, tool_names: list[str]) -> bool:
    text = (content or "").strip()
    if not text:
        return False
    if any(re.search(rf'"(name|tool)"\s*:\s*"{re.escape(t)}"', text) for t in tool_names):
        return True
    return False


def _build_task_trace(
    task: BenchmarkTask,
    model_spec: ModelSpec,
    strategy: StrategyName,
    config: RootConfig,
    hardware: HardwareProfile,
    score: Any,
    final_answer: str,
    had_initial_error: bool,
    retries_used: int,
    steps: list[StepTrace],
    runtime_error: str | None,
) -> TaskTrace:
    total_prompt = sum(s.prompt_tokens for s in steps)
    total_completion = sum(s.completion_tokens for s in steps)
    total_wall = round(sum(s.wall_time_s for s in steps), 4)
    total_eval = sum(s.eval_duration_s for s in steps)
    mean_tps = round(total_completion / total_eval, 2) if total_eval > 0 else 0.0

    return TaskTrace(
        experiment_name=config.experiment.name,
        model=model_spec.name,
        model_family=model_spec.family,
        params_b=model_spec.params_b,
        strategy=strategy,
        task_id=task.id,
        category=task.category,
        expected_step_count=task.expected_step_count,
        hardware=hardware,
        passed=score.passed,
        json_valid=score.json_valid,
        schema_valid=score.schema_valid,
        tool_correct=score.tool_correct,
        steps_completed=score.steps_completed,
        steps_expected=score.steps_expected,
        final_ok=score.final_ok,
        final_answer=final_answer,
        had_initial_error=had_initial_error,
        recovered=bool(had_initial_error and score.passed),
        retries_used=retries_used,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        total_tokens=total_prompt + total_completion,
        total_wall_time_s=total_wall,
        mean_tokens_per_sec=mean_tps,
        steps=steps,
        runtime_error=runtime_error,
    )
