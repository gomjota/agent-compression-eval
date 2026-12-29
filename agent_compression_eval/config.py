"""Data classes and loaders for evaluation configuration and datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .file_io import load_json
from .paths import (
    DEFAULT_CASES,
    DEFAULT_CONFIGS,
    DEFAULT_RUBRIC,
    PROJECT_ROOT,
    RESULTS_DIR,
)


@dataclass(frozen=True)
class StudySpec:
    """Paths and run conventions for one version of the study."""

    name: str
    cases_path: Path
    configs_path: Path
    rubric_path: Path
    runs_dir: Path
    results_dir: Path
    seeds: tuple[int, ...]
    stage_a_run: str
    stage_b_run_prefix: str
    stage_b_primary_configs: tuple[str, ...]
    stochastic_exclude_categories: tuple[str, ...]
    stage_c_config: str
    stage_c_repeat_run: str
    memory_path: Path


def default_v1_spec() -> StudySpec:
    """The frozen v1 study configuration."""
    return StudySpec(
        name="v1",
        cases_path=DEFAULT_CASES,
        configs_path=DEFAULT_CONFIGS,
        rubric_path=DEFAULT_RUBRIC,
        runs_dir=PROJECT_ROOT / "runs",
        results_dir=RESULTS_DIR,
        seeds=(101, 202, 303),
        stage_a_run="2026-12-28-greedy",
        stage_b_run_prefix="2026-12-28-sampling-",
        stage_b_primary_configs=("ref-f16kv", "q4-f16kv", "ref-q8kv", "q4-q8kv"),
        stochastic_exclude_categories=("long_context",),
        stage_c_config="ref-f16kv",
        stage_c_repeat_run="2026-12-28-greedy-repeat",
        memory_path=RESULTS_DIR / "memory-scaling.json",
    )


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def load_study_spec(path: str | Path | None = None) -> StudySpec:
    """Load a study specification JSON file, or return the v1 default."""
    if path is None:
        return default_v1_spec()
    raw = load_json(Path(path))
    return StudySpec(
        name=raw.get("name", Path(path).stem),
        cases_path=_resolve_project_path(raw.get("cases", "cases.json")),
        configs_path=_resolve_project_path(raw.get("configs", "configs.json")),
        rubric_path=_resolve_project_path(raw.get("rubric", "rubric.json")),
        runs_dir=_resolve_project_path(raw.get("runs_dir", "runs")),
        results_dir=_resolve_project_path(raw.get("results_dir", "results")),
        seeds=tuple(int(seed) for seed in raw.get("seeds", [101, 202, 303])),
        stage_a_run=raw.get("stage_a_run", "greedy"),
        stage_b_run_prefix=raw.get("stage_b_run_prefix", "sampling-"),
        stage_b_primary_configs=tuple(
            raw.get(
                "stage_b_primary_configs",
                ["ref-f16kv", "q4-f16kv", "ref-q8kv", "q4-q8kv"],
            )
        ),
        stochastic_exclude_categories=tuple(
            raw.get("stochastic_exclude_categories", ["long_context"])
        ),
        stage_c_config=raw.get("stage_c_config", "ref-f16kv"),
        stage_c_repeat_run=raw.get("stage_c_repeat_run", "greedy-repeat"),
        memory_path=_resolve_project_path(
            raw.get("memory_path", "results/memory-scaling.json")
        ),
    )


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
