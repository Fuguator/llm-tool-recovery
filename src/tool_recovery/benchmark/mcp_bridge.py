"""Deterministic bridge to Local Agent Bench's 10 MCP mock tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tool_recovery.benchmark.loader import BenchmarkTask, ensure_lab_on_path


@dataclass
class ToolExecutionResult:
    ok: bool
    output: dict[str, Any]
    error_message: str | None = None


class MCPToolBridge:
    """Provides tool schemas and deterministic per-task mock execution."""

    def __init__(self, localagentbench_dir: Path | str = "vendor/Localagentbench") -> None:
        ensure_lab_on_path(localagentbench_dir)
        from lab import tools as lab_tools  # type: ignore

        self._lab_tools = lab_tools
        self._openai_tools: list[dict[str, Any]] = lab_tools.openai_tools()
        self._schemas_by_name: dict[str, dict[str, Any]] = {
            item["function"]["name"]: item["function"]["parameters"]
            for item in self._openai_tools
        }
        self._descriptions_by_name: dict[str, str] = {
            item["function"]["name"]: item["function"]["description"]
            for item in self._openai_tools
        }

    @property
    def openai_tools(self) -> list[dict[str, Any]]:
        return self._openai_tools

    @property
    def tool_names(self) -> list[str]:
        return list(self._schemas_by_name.keys())

    def get_schema(self, tool_name: str) -> dict[str, Any] | None:
        return self._schemas_by_name.get(tool_name)

    def get_signature_summary(self, tool_name: str) -> str:
        schema = self._schemas_by_name.get(tool_name)
        if not schema:
            return f"Available tools: {', '.join(self.tool_names)}"
        props = schema.get("properties", {})
        req = set(schema.get("required", []))
        fields = [
            f"{k}: {v.get('type', 'any')}{'' if k in req else ' (optional)'}"
            for k, v in props.items()
        ]
        desc = self._descriptions_by_name.get(tool_name, "")
        return f"{tool_name}({', '.join(fields)}) — {desc}"

    def create_world(self, task: BenchmarkTask) -> Any:
        return self._lab_tools.World(
            files=task.raw.get("files"),
            search=task.raw.get("search"),
            errors=task.raw.get("errors"),
        )

    def execute(self, world: Any, tool_name: str, arguments: dict[str, Any]) -> ToolExecutionResult:
        res = world.call(tool_name, arguments)
        if isinstance(res, dict) and "error" in res:
            return ToolExecutionResult(ok=False, output=res, error_message=str(res["error"]))
        return ToolExecutionResult(ok=True, output=res, error_message=None)
