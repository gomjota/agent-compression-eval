#!/usr/bin/env python3
"""Build results_v2/environment.json from local file hashes and Modal GPU metadata."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_compression_eval.file_io import (  # noqa: E402
    load_json,
    sha256_file,
    utc_now,
    write_json,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gpu-environment",
        type=Path,
        default=ROOT / "results_v2" / "gpu-environment.json",
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "results_v2" / "environment.json"
    )
    args = parser.parse_args()

    v1_env = load_json(ROOT / "results" / "environment.json")
    gpu_env = load_json(args.gpu_environment)
    file_names = [
        "cases_v2.json",
        "configs_v2.json",
        "rubric_v2.json",
        "PROTOCOL_V2.md",
        "study_v2.json",
        "STUDY_V2.md",
        "README.md",
        "CITATION.cff",
        "scripts/build_v2_dataset.py",
        "scripts/modal_eval.py",
        "scripts/assemble_v2_runs.py",
        "scripts/capture_v2_environment.py",
    ]
    files = {}
    for name in file_names:
        path = ROOT / name
        if path.exists():
            files[name] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    for path in sorted((ROOT / "agent_compression_eval").glob("*.py")):
        name = str(path.relative_to(ROOT))
        files[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}

    output = {
        "generated_at": utc_now(),
        "hardware": {
            "platform": "Modal L40S GPU, CUDA 12.8.1 container",
            "gpu": gpu_env.get("gpu"),
            "cuda": gpu_env.get("cuda"),
            "gpu_environment_captured_at": gpu_env.get("generated_at"),
        },
        "runtime": {
            "llama_server_version": gpu_env.get("llama_server_version"),
            "python": gpu_env.get("python"),
            "platform": gpu_env.get("platform"),
        },
        "models": v1_env.get("models", {}),
        "files": files,
    }
    write_json(args.out, output)
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
