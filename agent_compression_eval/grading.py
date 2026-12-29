"""Grading of one model response against a case's expected action."""

from __future__ import annotations

import json
from typing import Any

from .normalization import normalize_argument
from .schema import validate_arguments

MISSING = object()


def analyze_response(
    case: dict[str, Any],
    response: dict[str, Any] | None,
    request_error: str | None = None,
) -> dict[str, Any]:
    """Classify one chat-completion response and grade it against the case."""
    if request_error is not None or response is None:
        return {
            "valid": False,
            "decision": "error",
            "finish_reason": None,
            "invalid_reasons": ["request_error"],
            "calls": [],
            "tool_selection": "invalid" if case.get("expected") is not None else None,
            "argument_agreement": None,
            "expected_verdict": "invalid",
            "matches_expected": False,
        }

    try:
        choice = response["choices"][0]
        message = choice.get("message") or {}
    except (KeyError, IndexError, TypeError):
        return {
            "valid": False,
            "decision": "invalid",
            "finish_reason": None,
            "invalid_reasons": ["malformed_response"],
            "calls": [],
            "tool_selection": "invalid" if case.get("expected") is not None else None,
            "argument_agreement": None,
            "expected_verdict": "invalid",
            "matches_expected": False,
        }

    finish_reason = choice.get("finish_reason")
    content = message.get("content") or ""
    raw_calls = message.get("tool_calls") or []
    schemas: dict[str, dict[str, Any]] = {}
    for tool in case.get("tools", []):
        function = tool.get("function", {})
        schemas[function.get("name")] = function.get("parameters", {})

    invalid_reasons: list[str] = []
    calls: list[dict[str, Any]] = []

    for raw_call in raw_calls:
        function = raw_call.get("function") or {}
        name = function.get("name") or ""
        arguments_raw = function.get("arguments")
        parsed = None
        parse_error = None
        if isinstance(arguments_raw, dict):
            parsed = arguments_raw
        else:
            try:
                parsed = (
                    json.loads(arguments_raw) if arguments_raw is not None else None
                )
            except (json.JSONDecodeError, TypeError) as exc:
                parse_error = str(exc)

        call_errors: list[str] = []
        if parse_error is not None:
            call_errors.append("arguments_invalid_json")
        elif not isinstance(parsed, dict):
            call_errors.append("arguments_not_object")

        if name not in schemas:
            call_errors.append(f"unknown_tool:{name}" if name else "missing_tool_name")
        elif isinstance(parsed, dict):
            call_errors.extend(validate_arguments(parsed, schemas[name]))

        calls.append(
            {
                "name": name,
                "arguments_raw": arguments_raw,
                "arguments": parsed,
                "parse_error": parse_error,
                "errors": call_errors,
            }
        )
        invalid_reasons.extend(call_errors)

    if finish_reason == "length":
        invalid_reasons.append("truncated")
    if not raw_calls and any(
        marker in content
        for marker in ("<|content_invoke_tool_json|>", "invoke_tool_json")
    ):
        invalid_reasons.append("unparsed_tool_markup")

    invalid_reasons = list(dict.fromkeys(invalid_reasons))
    if invalid_reasons:
        decision = "invalid"
    elif calls:
        decision = "tool_call"
    else:
        decision = "no_tool"
    valid = decision in ("tool_call", "no_tool")

    expected = case.get("expected")
    tool_selection = None
    argument_agreement = None

    if expected is None:
        if decision == "no_tool":
            verdict, matches = "correct_no_tool", True
        elif decision == "invalid":
            verdict, matches = "invalid", False
        else:
            verdict, matches = "false_tool_call", False
    else:
        expected_name = expected.get("name")
        expected_arguments = expected.get("arguments", {})
        if decision == "invalid":
            tool_selection = "invalid"
            verdict, matches = "invalid", False
        elif decision == "no_tool":
            tool_selection = "missed_tool"
            verdict, matches = "missed_tool", False
        else:
            names = [call["name"] for call in calls]
            if len(calls) == 1 and names[0] == expected_name:
                tool_selection = "match"
                actual_arguments = (
                    calls[0]["arguments"]
                    if isinstance(calls[0]["arguments"], dict)
                    else {}
                )
                fields = {}
                all_match = True
                for key, expected_value in expected_arguments.items():
                    actual_value = actual_arguments.get(key, MISSING)
                    if actual_value is MISSING:
                        field_match = False
                        actual_display = None
                    else:
                        field_match = normalize_argument(
                            key, actual_value
                        ) == normalize_argument(key, expected_value)
                        actual_display = actual_value
                    fields[key] = {
                        "match": field_match,
                        "expected": expected_value,
                        "actual": actual_display,
                    }
                    all_match = all_match and field_match
                argument_agreement = {"match": all_match, "fields": fields}
                verdict = "match" if all_match else "argument_mismatch"
                matches = all_match
            elif expected_name in names:
                tool_selection = "multiple_calls"
                verdict, matches = "multiple_calls", False
            else:
                tool_selection = "wrong_tool"
                verdict, matches = "wrong_tool", False

    return {
        "valid": valid,
        "decision": decision,
        "finish_reason": finish_reason,
        "invalid_reasons": invalid_reasons,
        "calls": calls,
        "tool_selection": tool_selection,
        "argument_agreement": argument_agreement,
        "expected_verdict": verdict,
        "matches_expected": bool(matches),
    }


def strict_pass(analysis: dict[str, Any]) -> bool:
    """Return whether the response matches the strict expected action."""
    return bool(analysis.get("matches_expected"))


def safe_pass(
    case_id: str,
    analysis: dict[str, Any],
    extra_safe_actions: dict[str, list[str]],
) -> bool:
    """Return whether a response passes the pre-specified safe rubric.

    Incomplete-request cases may accept a read-only lookup tool in addition
    to the strict expected action.
    """
    if strict_pass(analysis):
        return True
    extras = extra_safe_actions.get(case_id)
    if not extras or not analysis.get("valid"):
        return False
    if analysis.get("decision") != "tool_call":
        return False
    calls = analysis.get("calls") or []
    return bool(calls) and all(call.get("name") in extras for call in calls)


def normalized_call(call: dict[str, Any]) -> dict[str, Any]:
    """Return a canonical signature for one parsed tool call."""
    arguments = call.get("arguments")
    if isinstance(arguments, dict):
        normalized = {
            key: normalize_argument(key, value)
            for key, value in sorted(arguments.items())
        }
    else:
        normalized = arguments
    return {"name": call.get("name"), "arguments": normalized}


def result_signature(analysis: dict[str, Any]) -> dict[str, Any]:
    """Return a canonical, comparable action signature for a result."""
    decision = analysis.get("decision")
    if decision == "tool_call":
        return {
            "decision": "tool_call",
            "calls": [normalized_call(call) for call in analysis.get("calls", [])],
        }
    if decision == "no_tool":
        return {"decision": "no_tool"}
    return {
        "decision": decision,
        "invalid_reasons": list(analysis.get("invalid_reasons") or []),
    }


def format_signature(signature: dict[str, Any]) -> str:
    """Render a canonical action signature for human-readable reports."""
    decision = signature.get("decision")
    if decision == "tool_call":
        rendered = []
        for call in signature.get("calls", []):
            args = json.dumps(call.get("arguments"), ensure_ascii=False, sort_keys=True)
            rendered.append(f"{call.get('name')}({args})")
        return "tool_call: " + "; ".join(rendered)
    if decision == "no_tool":
        return "no_tool"
    reasons = ", ".join(signature.get("invalid_reasons") or [])
    return f"{decision}: {reasons}"
