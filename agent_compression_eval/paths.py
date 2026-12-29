"""Repository-relative paths used by the command-line tools."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIGS = PROJECT_ROOT / "configs.json"
DEFAULT_CASES = PROJECT_ROOT / "cases.json"
DEFAULT_RUBRIC = PROJECT_ROOT / "rubric.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "runs"
RESULTS_DIR = PROJECT_ROOT / "results"
