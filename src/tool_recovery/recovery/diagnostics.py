"""Prompt builders for S1 (Blind Retry) and S2 (Schema-Guided Diagnostic Retry)."""

from __future__ import annotations

import json
from typing import Any

from tool_recovery.recovery.validator import ValidationResult


def build_blind_retry_prompt(is_json_task: bool = False) -> str:
    """S1: Generic failure notice with zero schema or diagnostic details."""
    if is_json_task:
        return "Your previous JSON response was invalid. Please fix it and return only a valid JSON object."
    return "Your previous tool call failed. Please fix it and try again."


def build_json_diagnostic_prompt(result: ValidationResult, schema: dict[str, Any] | None) -> str:
    """S2 diagnostic feedback for Strict JSON tasks."""
    lines = [
        f"[SCHEMA VALIDATION ERROR - {result.error_type}]",
        f"Details: {result.summary}",
    ]
    if schema:
        lines.append(f"Expected JSON Schema: {json.dumps(schema, separators=(',', ':'))}")
    lines.append("Return ONLY a valid JSON object (no markdown fences, no commentary) that fixes these exact issues.")
    return "\n".join(lines)


def build_tool_diagnostic_prompt(
    error_type: str,
    summary: str,
    expected_signature: str,
) -> str:
    """S2 concise structured diagnostic feedback for tool-calling errors."""
    return (
        f"[DIAGNOSTIC VALIDATOR - {error_type}]\n"
        f"Issue: {summary}\n"
        f"Expected signature: {expected_signature}\n"
        "Correct the tool call using the exact parameter names, types, and format required."
    )
