"""Deterministic validator for JSON outputs and tool-call invocations."""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft7Validator

from tool_recovery.logging.trace_schema import FailureCode


@dataclass
class ValidationResult:
    ok: bool
    error_type: str | None = None
    failure_code: FailureCode | None = None
    summary: str | None = None
    violations: list[str] = field(default_factory=list)
    parsed_data: Any = None
    suggested_tools: list[str] = field(default_factory=list)


def validate_strict_json(raw_text: str, schema: dict[str, Any] | None) -> ValidationResult:
    """Validate strict JSON syntax (F1) and JSON Schema conformance (F2)."""
    text = (raw_text or "").strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return ValidationResult(
            ok=False,
            error_type="json_syntax",
            failure_code="F1",
            summary=f"Invalid JSON syntax at line {exc.lineno}, col {exc.colno}: {exc.msg}",
            violations=[f"JSONDecodeError: {exc.msg}"],
        )

    if schema:
        validator = Draft7Validator(schema)
        errors = sorted(validator.iter_errors(parsed), key=lambda e: list(e.path))
        if errors:
            violations = [_format_schema_error(e) for e in errors]
            return ValidationResult(
                ok=False,
                error_type="schema_violation",
                failure_code="F2",
                summary="; ".join(violations[:4]),
                violations=violations,
                parsed_data=parsed,
            )

    return ValidationResult(ok=True, parsed_data=parsed)


def validate_tool_call(
    tool_name: str,
    raw_arguments: Any,
    tool_schemas: dict[str, dict[str, Any]],
) -> ValidationResult:
    """Validate tool name (F3), JSON arguments syntax (F1), and argument schema (F2)."""
    available = list(tool_schemas.keys())

    if not tool_name or tool_name not in tool_schemas:
        suggestions = difflib.get_close_matches(tool_name or "", available, n=3, cutoff=0.4)
        hint = f" Closest valid tools: {', '.join(suggestions)}." if suggestions else ""
        return ValidationResult(
            ok=False,
            error_type="unknown_tool",
            failure_code="F3",
            summary=f"Unknown tool '{tool_name}'.{hint} Valid tools: {', '.join(available)}",
            violations=[f"Unknown tool: {tool_name}"],
            suggested_tools=suggestions,
        )

    if isinstance(raw_arguments, str):
        try:
            args = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            return ValidationResult(
                ok=False,
                error_type="json_syntax",
                failure_code="F1",
                summary=f"Tool '{tool_name}' arguments are not valid JSON: {exc.msg}",
                violations=[f"JSONDecodeError in arguments: {exc.msg}"],
            )
    elif isinstance(raw_arguments, dict):
        args = raw_arguments
    else:
        return ValidationResult(
            ok=False,
            error_type="schema_violation",
            failure_code="F2",
            summary=f"Tool '{tool_name}' arguments must be a JSON object, got {type(raw_arguments).__name__}.",
            violations=["Arguments must be a JSON object"],
        )

    if not isinstance(args, dict):
        return ValidationResult(
            ok=False,
            error_type="schema_violation",
            failure_code="F2",
            summary=f"Tool '{tool_name}' arguments must be a JSON object, got {type(args).__name__}.",
            violations=["Arguments must be a JSON object"],
        )

    schema = dict(tool_schemas[tool_name])
    # Enforce strict check against hallucinated extra parameters too
    schema.setdefault("additionalProperties", False)
    validator = Draft7Validator(schema)
    errors = sorted(validator.iter_errors(args), key=lambda e: list(e.path))
    if errors:
        violations = [_format_schema_error(e) for e in errors]
        return ValidationResult(
            ok=False,
            error_type="schema_violation",
            failure_code="F2",
            summary=f"Argument schema violation for '{tool_name}': " + "; ".join(violations[:4]),
            violations=violations,
            parsed_data=args,
        )

    return ValidationResult(ok=True, parsed_data=args)


def canonical_call_key(tool_name: str, args: Any) -> str:
    """Stable hashable key to detect identical repetitive retry loops (F5)."""
    try:
        serialized = json.dumps(args, sort_keys=True, default=str)
    except Exception:
        serialized = str(args)
    return f"{tool_name}::{serialized}"


def _format_schema_error(err: Any) -> str:
    path = ".".join(str(p) for p in err.path)
    if path:
        return f"field '{path}': {err.message}"
    return str(err.message)
