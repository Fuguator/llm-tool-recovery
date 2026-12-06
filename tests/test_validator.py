"""Unit tests for deterministic JSON & tool-call validator."""

from __future__ import annotations

from tool_recovery.recovery.validator import (
    canonical_call_key,
    validate_strict_json,
    validate_tool_call,
)

SCHEMAS = {
    "get_weather": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
    "convert_currency": {
        "type": "object",
        "properties": {
            "amount": {"type": "number"},
            "from_currency": {"type": "string"},
            "to_currency": {"type": "string"},
        },
        "required": ["amount", "from_currency", "to_currency"],
    },
}


def test_validate_strict_json_syntax_error_f1() -> None:
    res = validate_strict_json('{"name": "Ana", "age": }', None)
    assert not res.ok
    assert res.failure_code == "F1"
    assert res.error_type == "json_syntax"


def test_validate_strict_json_schema_violation_f2() -> None:
    schema = {
        "type": "object",
        "required": ["name", "age"],
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    }
    res = validate_strict_json('{"name": "Ana", "age": "thirty"}', schema)
    assert not res.ok
    assert res.failure_code == "F2"
    assert "age" in (res.summary or "")


def test_validate_tool_call_unknown_tool_f3() -> None:
    res = validate_tool_call("get_weathr", {"city": "Paris, FR"}, SCHEMAS)
    assert not res.ok
    assert res.failure_code == "F3"
    assert "get_weather" in res.suggested_tools


def test_validate_tool_call_missing_required_and_type_f2() -> None:
    res = validate_tool_call("convert_currency", {"amount": "100", "from_currency": "USD"}, SCHEMAS)
    assert not res.ok
    assert res.failure_code == "F2"
    assert "to_currency" in (res.summary or "")


def test_validate_tool_call_ok() -> None:
    res = validate_tool_call("get_weather", {"city": "Tokyo, JP"}, SCHEMAS)
    assert res.ok
    assert res.parsed_data == {"city": "Tokyo, JP"}


def test_canonical_call_key_order_independent() -> None:
    k1 = canonical_call_key("convert_currency", {"amount": 10, "from_currency": "USD", "to_currency": "EUR"})
    k2 = canonical_call_key("convert_currency", {"to_currency": "EUR", "amount": 10, "from_currency": "USD"})
    assert k1 == k2
