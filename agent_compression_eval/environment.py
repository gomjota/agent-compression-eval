"""Capture sanitized hardware, runtime, model and file provenance."""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import load_config_file
from .file_io import sha256_file, utc_now, write_json
from .paths import DEFAULT_CONFIGS, PROJECT_ROOT, RESULTS_DIR
from .server import llama_version

_HARDWARE_KEYS = (
    "Model Name",
    "Model Identifier",
    "Chip",
    "Total Number of Cores",
    "Memory",
)


def _run(command: list[str]) -> str:
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=60)
        return (completed.stdout or completed.stderr).strip()
    except Exception as exc:
        return f"error: {exc}"


def _sysctl(name: str) -> str:
    return _run(["sysctl", "-n", name])


def _hardware_summary() -> dict[str, Any]:
    """Collect only non-identifying hardware fields.

    Raw ``system_profiler`` output contains serial numbers, hardware UUIDs and
    provisioning identifiers, so this function whitelists safe fields.
    """
    summary: dict[str, Any] = {}
    hardware_text = _run(["system_profiler", "SPHardwareDataType"])
    for line in hardware_text.splitlines():
        stripped = line.strip()
        for key in _HARDWARE_KEYS:
            prefix = f"{key}:"
            if stripped.startswith(prefix):
                summary[key.lower().replace(" ", "_")] = stripped[len(prefix) :].strip()
    displays_text = _run(["system_profiler", "SPDisplaysDataType"])
    gpu_lines = [line.strip() for line in displays_text.splitlines()]
    for line in gpu_lines:
        if line.startswith("Chipset Model:") and "gpu_model" not in summary:
            summary["gpu_model"] = line.split(":", 1)[1].strip()
        if line.startswith("Total Number of Cores:") and "gpu_cores" not in summary:
            summary["gpu_cores"] = int(line.split(":", 1)[1].strip())
        if line.startswith("Metal Support:") and "metal_support" not in summary:
            summary["metal_support"] = line.split(":", 1)[1].strip()
    summary["macos_product_version"] = _run(["sw_vers", "-productVersion"])
    summary["macos_build_version"] = _run(["sw_vers", "-buildVersion"])
    memory = _sysctl("hw.memsize")
    summary["memory_bytes"] = int(memory) if memory.isdigit() else None
    summary["cpu_cores_total"] = (
        int(_sysctl("hw.ncpu")) if _sysctl("hw.ncpu").isdigit() else None
    )
    perf = _sysctl("hw.perflevel0.physicalcpu")
    eff = _sysctl("hw.perflevel1.physicalcpu")
    summary["cpu_cores_performance"] = int(perf) if perf.isdigit() else None
    summary["cpu_cores_efficiency"] = int(eff) if eff.isdigit() else None
    return summary


def _project_files() -> dict[str, dict[str, Any]]:
    """List hashed source and data files tracked for provenance."""
    candidates: list[Path] = [
        PROJECT_ROOT / name
        for name in (
            "cases.json",
            "configs.json",
            "rubric.json",
            "PROTOCOL.md",
            "STUDY.md",
            "README.md",
            "LICENSE",
            "CITATION.cff",
            "pyproject.toml",
        )
    ]
    candidates.extend(sorted((PROJECT_ROOT / "agent_compression_eval").glob("*.py")))
    candidates.extend(sorted((PROJECT_ROOT / "tests").glob("*.py")))
    candidates.append(PROJECT_ROOT / ".github" / "workflows" / "ci.yml")
    files: dict[str, dict[str, Any]] = {}
    for path in candidates:
        if not path.exists():
            continue
        files[str(path.relative_to(PROJECT_ROOT))] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return files


def capture_environment(
    configs_path: Path = DEFAULT_CONFIGS, out_path: Path | None = None
) -> dict[str, Any]:
    """Record sanitized hardware, runtime, model and repository hashes."""
    config_file = load_config_file(configs_path)
    models_dir = Path(os.path.expanduser(config_file.models_dir))
    model_names = sorted({config.model for config in config_file.configs})
    models: dict[str, dict[str, Any]] = {}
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

    env = {
        "generated_at": utc_now(),
        "hardware": _hardware_summary(),
        "runtime": {
            "llama_server_version": llama_version(
                os.environ.get("LLAMA_SERVER", "llama-server")
            ),
            "python": sys.version,
            "platform": platform.platform(),
        },
        "models": models,
        "files": _project_files(),
    }
    target = out_path or (RESULTS_DIR / "environment.json")
    write_json(target, env)
    print(f"Saved {target}")
    return env


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for capture-environment."""
    parser = argparse.ArgumentParser(
        prog="python -m agent_compression_eval capture-environment",
        description="Record sanitized hardware, runtime, model and file hashes.",
    )
    parser.add_argument("--configs", type=Path, default=DEFAULT_CONFIGS)
    args = parser.parse_args(argv)
    capture_environment(args.configs)
    return 0
