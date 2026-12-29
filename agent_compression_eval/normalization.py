"""Argument normalization rules fixed before running the study.

The rules are intentionally conservative and documented in README.md and
PROTOCOL.md. They only erase differences that do not change the meaning of a
tool call: Unicode normalization, whitespace, case, and 12/24-hour time
formatting.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::\d{2})?\s*([AaPp][Mm])?$")


def normalize_text(value: str) -> str:
    """Normalize a free-form string for comparison."""
    value = unicodedata.normalize("NFC", value).strip()
    return re.sub(r"\s+", " ", value).casefold()


def normalize_time(value: str) -> str:
    """Convert common time representations to 24-hour HH:MM."""
    text = unicodedata.normalize("NFC", value).strip()
    match = _TIME_RE.match(text)
    if not match:
        return normalize_text(value)
    hour = int(match.group(1))
    minute = int(match.group(2))
    suffix = match.group(3)
    if minute > 59:
        return normalize_text(value)
    if suffix:
        suffix = suffix.upper()
        if not 1 <= hour <= 12:
            return normalize_text(value)
        if suffix == "AM":
            hour = 0 if hour == 12 else hour
        else:
            hour = 12 if hour == 12 else hour + 12
    if hour > 23:
        return normalize_text(value)
    return f"{hour:02d}:{minute:02d}"


def normalize_argument(name: str, value: Any) -> Any:
    """Normalize one tool argument value based on its field name."""
    if name == "time" and isinstance(value, str):
        return normalize_time(value)
    if isinstance(value, str):
        return normalize_text(value)
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        return [normalize_argument(name, item) for item in value]
    if isinstance(value, dict):
        return {
            key: normalize_argument(key, item) for key, item in sorted(value.items())
        }
    return value
