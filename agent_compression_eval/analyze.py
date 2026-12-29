"""Command-line entry point for the study analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from .analysis import (
    StudyContext,
    analyze_memory,
    analyze_stage_a,
    analyze_stage_b,
    analyze_stage_c,
)
from .config import load_study_spec
from .file_io import write_json
from .tables import build_tables


def main(argv: list[str] | None = None) -> int:
    """Run all stages and write analysis.json and tables.md."""
    parser = argparse.ArgumentParser(
        prog="python -m agent_compression_eval analyze",
        description="Run the study analysis and regenerate result tables.",
    )
    parser.add_argument(
        "--study",
        type=Path,
        default=None,
        help="Study specification JSON file (defaults to the frozen v1 study)",
    )
    args = parser.parse_args(argv)
    study = StudyContext.from_spec(load_study_spec(args.study))
    stage_a = analyze_stage_a(study)
    stage_b = analyze_stage_b(study)
    stage_c = analyze_stage_c(study)
    memory = analyze_memory(study)
    output = {
        "stage_a_exploratory_greedy": stage_a,
        "stage_b_stochastic": stage_b,
        "stage_c_greedy_repeat": stage_c,
        "stage_d_memory_scaling": memory,
    }
    study.results_dir.mkdir(parents=True, exist_ok=True)
    write_json(study.results_dir / "analysis.json", output)
    tables = build_tables(
        stage_a,
        stage_b,
        stage_c,
        memory,
        config_names=study.config_names,
        baseline=study.baseline,
    )
    (study.results_dir / "tables.md").write_text(tables + "\n", encoding="utf-8")
    print(f"Saved {study.results_dir / 'analysis.json'}")
    print(f"Saved {study.results_dir / 'tables.md'}")
    return 0
