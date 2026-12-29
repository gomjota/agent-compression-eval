"""Unified command-line interface for the compression evaluation toolkit."""

from __future__ import annotations

import sys

USAGE = """Usage: python -m agent_compression_eval <command> [options]

Commands:
  evaluate              Run configurations against a case set with llama-server
  analyze               Run the statistical analysis and regenerate result tables
  memory-bench          Measure llama.cpp startup memory across context sizes
  capture-environment   Record sanitized hardware, runtime and file hashes

Run `python -m agent_compression_eval <command> --help` for command options.
"""


def main(argv: list[str] | None = None) -> int:
    """Dispatch to the selected subcommand."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in ("-h", "--help"):
        print(USAGE)
        return 0
    command, rest = arguments[0], arguments[1:]
    if command == "evaluate":
        from .evaluate import main as run
    elif command == "analyze":
        from .analyze import main as run
    elif command == "memory-bench":
        from .memory_bench import main as run
    elif command == "capture-environment":
        from .environment import main as run
    else:
        print(f"Unknown command: {command}\n", file=sys.stderr)
        print(USAGE, file=sys.stderr)
        return 2
    return run(rest)
