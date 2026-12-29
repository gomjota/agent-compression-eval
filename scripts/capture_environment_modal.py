#!/usr/bin/env python3
"""Build results/environment.json from local file hashes and Modal GPU metadata."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_compression_eval.config import load_config_file  # noqa: E402
from agent_compression_eval.file_io import (  # noqa: E402
    load_json,
    sha256_file,
    utc_now,
    write_json,
)
from agent_compression_eval.paths import (  # noqa: E402
    DEFAULT_CONFIGS,
    RESULTS_DIR,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gpu-environment",
        type=Path,
        default=RESULTS_DIR / "gpu-environment.json",
    )
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "environment.json")
    parser.add_argument("--configs", type=Path, default=DEFAULT_CONFIGS)
    args = parser.parse_args()

    config_file = load_config_file(args.configs)
    models_dir = Path(os.path.expanduser(config_file.models_dir))
    gpu_env = load_json(args.gpu_environment)
    file_names = [
        "cases.json",
        "configs.json",
        "rubric.json",
        "PROTOCOL.md",
        "STUDY.md",
        "README.md",
        "CITATION.cff",
        "pyproject.toml",
        "scripts/build_dataset.py",
        "scripts/modal_eval.py",
        "scripts/assemble_runs.py",
        "scripts/capture_environment_modal.py",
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

    model_names = sorted({config.model for config in config_file.configs})
    models = {}
    for name in model_names:
        path = models_dir / name
        if path.exists():
            print(
                f"hashing {name} ({path.stat().st_size / (1024**3):.1f} GiB)",
                flush=True,
            )
            models[name] = {
                "path_label": f"<models_dir>/{name}",
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        else:
            models[name] = {"path_label": f"<models_dir>/{name}", "missing": True}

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
        "models": models,
        "files": files,
    }
    write_json(args.out, output)
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
