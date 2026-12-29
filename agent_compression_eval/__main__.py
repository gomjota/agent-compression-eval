"""Allow ``python -m agent_compression_eval`` execution."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
