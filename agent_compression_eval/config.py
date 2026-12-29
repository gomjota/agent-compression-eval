"""Data classes and loaders for evaluation configuration and datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .file_io import load_json


@dataclass(frozen=True)
class EvaluationSettings:
    """Runtime settings for one evaluation invocation."""

    run_id: str
    models_dir: str
    llama_server: str
    reasoning_effort: str
    temperature: float
    top_k: int
    seed: int
    max_tokens: int
    ctx_size: int
    ngl: int
    parallel: int
    port: int
    server_start_timeout_s: float
    request_timeout_s: float


@dataclass(frozen=True)
class ModelConfiguration:
    """One point in the compression factorial design."""

    name: str
    description: str
    model: str
    kv_type: str


@dataclass(frozen=True)
class ConfigFile:
    """Parsed configs.json document."""

    models_dir: str
    baseline: str
    defaults: dict[str, Any]
    configs: tuple[ModelConfiguration, ...]


def load_config_file(path: Path) -> ConfigFile:
    """Load configs.json into typed records."""
    document = load_json(path)
    configs = tuple(
        ModelConfiguration(
            name=item["name"],
            description=item.get("description", ""),
            model=item["model"],
            kv_type=item["kv_type"],
        )
        for item in document.get("configs", [])
    )
    return ConfigFile(
        models_dir=document.get(
            "models_dir", "~/.cache/agent-compression-eval/models/inkling-2-mini"
        ),
        baseline=document.get("baseline", "ref-f16kv"),
        defaults=dict(document.get("defaults", {})),
        configs=configs,
    )


def load_cases(path: Path) -> list[dict[str, Any]]:
    """Load and lightly validate a cases file."""
    cases = load_json(path)
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases file must contain a non-empty JSON list")
    seen: set[str] = set()
    for case in cases:
        case_id = case.get("id")
        if not case_id:
            raise ValueError("every case requires an id")
        if case_id in seen:
            raise ValueError(f"duplicate case id: {case_id}")
        seen.add(case_id)
    return cases


def load_safe_rubric(path: Path) -> dict[str, list[str]]:
    """Load the extra safe-acceptable actions keyed by case id."""
    if not path.exists():
        return {}
    document = load_json(path)
    return dict(document.get("extra_safe_actions", {}))
