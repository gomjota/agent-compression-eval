"""Command-line entry point for the study analysis."""

from __future__ import annotations

from .analysis import (
    analyze_memory,
    analyze_stage_a,
    analyze_stage_b,
    analyze_stage_c,
)
from .file_io import write_json
from .paths import RESULTS_DIR
from .tables import build_tables


def main(argv: list[str] | None = None) -> int:
    """Run all stages, write analysis.json and tables.md."""
    stage_a = analyze_stage_a()
    stage_b = analyze_stage_b()
    stage_c = analyze_stage_c()
    memory = analyze_memory()
    output = {
        "stage_a_exploratory_greedy": stage_a,
        "stage_b_stochastic": stage_b,
        "stage_c_greedy_repeat": stage_c,
        "stage_d_memory_scaling": memory,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    write_json(RESULTS_DIR / "analysis.json", output)
    (RESULTS_DIR / "tables.md").write_text(
        build_tables(stage_a, stage_b, stage_c, memory) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {RESULTS_DIR / 'analysis.json'}")
    print(f"Saved {RESULTS_DIR / 'tables.md'}")
    return 0
