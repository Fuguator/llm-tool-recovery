"""Unit tests for S0, S1, and S2 recovery strategies using a deterministic mock LLM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tool_recovery.benchmark.loader import load_tasks
from tool_recovery.benchmark.mcp_bridge import MCPToolBridge
from tool_recovery.config import load_config
from tool_recovery.llm.ollama_client import ChatResponse
from tool_recovery.logging.trace_schema import HardwareProfile
from tool_recovery.recovery.strategies import execute_task


class MockLLMClient:
    def __init__(self, responses: list[ChatResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> ChatResponse:
        self.calls.append([dict(m) for m in messages])
        return self._responses.pop(0)


def test_loader_loads_85_deterministic_tasks() -> None:
    tasks = load_tasks("vendor/Localagentbench")
    assert len(tasks) == 85
    counts = {}
    for t in tasks:
        counts[t.category] = counts.get(t.category, 0) + 1
    assert counts == {"json": 25, "tool": 25, "multistep": 25, "recovery": 10}


def test_json_task_s0_fails_while_s2_recovers() -> None:
    cfg = load_config(Path("configs/experiment.yaml"))
    bridge = MCPToolBridge(cfg.paths.localagentbench_dir)
    hw = HardwareProfile.detect()
    task = [t for t in load_tasks(cfg.paths.localagentbench_dir, ["json"]) if t.id == "json-01"][0]

    bad_resp = ChatResponse(content='{"name": "Maria Lopez", "age": "34"}', prompt_tokens=100, completion_tokens=20, wall_time_s=0.4, eval_duration_s=0.4, tokens_per_sec=50.0)
    good_resp = ChatResponse(content='{"name": "Maria Lopez", "age": 34, "city": "Quito"}', prompt_tokens=150, completion_tokens=25, wall_time_s=0.5, eval_duration_s=0.5, tokens_per_sec=50.0)

    # S0 does not retry -> fails
    t_s0 = execute_task(task, cfg.models[0], "S0", MockLLMClient([bad_resp]), bridge, cfg, hw)
    assert not t_s0.passed
    assert t_s0.retries_used == 0

    # S2 injects schema-guided diagnostic -> recovers on attempt 1
    mock_s2 = MockLLMClient([bad_resp, good_resp])
    t_s2 = execute_task(task, cfg.models[0], "S2", mock_s2, bridge, cfg, hw)
    assert t_s2.passed
    assert t_s2.had_initial_error
    assert t_s2.recovered
    assert t_s2.retries_used == 1
    assert "[SCHEMA VALIDATION ERROR" in mock_s2.calls[1][-1]["content"]


def test_recovery_tool_task_s2_guides_tool_error() -> None:
    cfg = load_config(Path("configs/experiment.yaml"))
    bridge = MCPToolBridge(cfg.paths.localagentbench_dir)
    hw = HardwareProfile.detect()
    task = [t for t in load_tasks(cfg.paths.localagentbench_dir, ["recovery"]) if t.id == "rec-02"][0]

    # Turn 1: model passes ambiguous city "Bogota" -> mock tool returns error
    r1 = ChatResponse(
        content="",
        tool_calls=[{"function": {"name": "get_weather", "arguments": {"city": "Bogota"}}}],
        prompt_tokens=120,
        completion_tokens=15,
        wall_time_s=0.3,
        eval_duration_s=0.3,
        tokens_per_sec=50.0,
    )
    # Turn 2: model fixes city to "Bogota, CO"
    r2 = ChatResponse(
        content="",
        tool_calls=[{"function": {"name": "get_weather", "arguments": {"city": "Bogota, CO"}}}],
        prompt_tokens=180,
        completion_tokens=18,
        wall_time_s=0.35,
        eval_duration_s=0.35,
        tokens_per_sec=51.4,
    )
    # Turn 3: final answer
    r3 = ChatResponse(
        content="The current weather in Bogota, Colombia is 15°C and clear.",
        tool_calls=[],
        prompt_tokens=210,
        completion_tokens=14,
        wall_time_s=0.25,
        eval_duration_s=0.25,
        tokens_per_sec=56.0,
    )

    mock = MockLLMClient([r1, r2, r3])
    trace = execute_task(task, cfg.models[0], "S2", mock, bridge, cfg, hw)
    assert trace.passed
    assert trace.had_initial_error
    assert trace.recovered
    assert trace.retries_used == 1
    assert "[DIAGNOSTIC VALIDATOR - tool_error]" in mock.calls[1][-1]["content"]
