"""Minimal JSON Schema validation for model-generated tool arguments."""

from __future__ import annotations

from typing import Any


def _type_ok(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "null":
        return value is None
    return True


def validate_arguments(arguments: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """Return schema error labels for parsed tool arguments."""
    errors: list[str] = []
    properties = (schema or {}).get("properties", {})
    required = (schema or {}).get("required", [])
    for key in required:
        if key not in arguments:
            errors.append(f"missing_required_argument:{key}")
    for key, value in arguments.items():
        prop = properties.get(key)
        if prop is None:
            errors.append(f"unexpected_argument:{key}")
            continue
        expected_type = prop.get("type")
        if expected_type:
            allowed = (
                expected_type if isinstance(expected_type, list) else [expected_type]
            )
            if not any(_type_ok(value, item) for item in allowed):
                errors.append(f"argument_type_mismatch:{key}")
                continue
        if "enum" in prop and value not in prop["enum"]:
            errors.append(f"argument_not_in_enum:{key}")
    return errors
