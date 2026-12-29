"""Measure llama.cpp startup memory for every configuration and context size."""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .config import EvaluationSettings, load_config_file
from .file_io import utc_now, write_json
from .paths import DEFAULT_CONFIGS, PROJECT_ROOT, RESULTS_DIR
from .server import (
    build_server_command,
    parse_llama_memory,
    rss_mib,
    start_server,
    stop_server,
)

CTX_SIZES = [8192, 32768, 131072, 262144]
PORT = 8095


def _settings_for_memory_bench() -> EvaluationSettings:
    return EvaluationSettings(
        run_id="memory-bench",
        models_dir="",
        llama_server=os.environ.get("LLAMA_SERVER", "llama-server"),
        reasoning_effort="low",
        temperature=0.0,
        top_k=1,
        seed=42,
        max_tokens=2048,
        ctx_size=8192,
        ngl=99,
        parallel=1,
        port=PORT,
        server_start_timeout_s=240.0,
        request_timeout_s=600.0,
    )


def run_memory_bench(
    configs_path: Path = DEFAULT_CONFIGS,
    out_path: Path | None = None,
    *,
    models_dir: str | None = None,
    llama_server: str | None = None,
    out_root: Path | None = None,
) -> dict[str, Any]:
    """Start each config at each context size and collect allocation memory."""
    config_file = load_config_file(configs_path)
    resolved_models_dir = Path(os.path.expanduser(models_dir or config_file.models_dir))
    server_bin = llama_server or os.environ.get("LLAMA_SERVER", "llama-server")
    log_root = out_root or (PROJECT_ROOT / "runs" / "memory-scaling")
    base_settings = _settings_for_memory_bench()
    results: list[dict[str, Any]] = []

    for config in config_file.configs:
        model_path = resolved_models_dir / config.model
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model: {model_path}")
        for ctx_size in CTX_SIZES:
            log_path = log_root / config.name / f"ctx-{ctx_size}.log"
            log_rel = log_path
            settings = replace(
                base_settings,
                models_dir=str(resolved_models_dir),
                llama_server=server_bin,
                ctx_size=ctx_size,
                ngl=config_file.defaults.get("ngl", 99),
            )
            command = build_server_command(
                settings.llama_server, model_path, config, settings
            )
            started = time.time()
            process = None
            log_file = None
            entry: dict[str, Any] = {
                "config": config.name,
                "kv_type": config.kv_type,
                "model": config.model,
                "ctx_size": ctx_size,
            }
            try:
                process, log_file = start_server(
                    command, log_path, PORT, settings.server_start_timeout_s
                )
                rss = rss_mib(process.pid)
                startup_s = round(time.time() - started, 2)
                stop_server(process, log_file)
                process = None
                log_file = None
                memory = parse_llama_memory(
                    log_path.read_text(encoding="utf-8", errors="replace")
                )
                memory["rss_after_load_mib"] = rss
                entry.update(
                    {
                        "status": "ok",
                        "startup_s": startup_s,
                        "memory": memory,
                        "log": str(log_rel),
                    }
                )
                print(
                    f"{config.name:10s} ctx={ctx_size:7d} model={memory.get('model_mib')} "
                    f"kv={memory.get('kv_cache_mib')} total_state={memory.get('total_state_mib')} "
                    f"rss={rss} MiB"
                )
            except Exception as exc:
                if process is not None:
                    stop_server(process, log_file)
                entry.update({"status": "error", "error": str(exc)})
                print(f"{config.name:10s} ctx={ctx_size:7d} ERROR {exc}")
            results.append(entry)

    output = {
        "generated_at": utc_now(),
        "ctx_sizes": CTX_SIZES,
        "results": results,
    }
    target = out_path or (RESULTS_DIR / "memory-scaling.json")
    write_json(target, output)
    print(f"Saved {target}")
    return output


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for memory-bench."""
    parser = argparse.ArgumentParser(
        prog="python -m agent_compression_eval memory-bench",
        description="Measure llama.cpp startup memory across context sizes.",
    )
    parser.add_argument("--configs", type=Path, default=DEFAULT_CONFIGS)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--llama-server", default=None)
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--results-file", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        output = run_memory_bench(
            args.configs,
            args.results_file,
            models_dir=args.models_dir,
            llama_server=args.llama_server,
            out_root=args.out_root,
        )
    except FileNotFoundError as exc:
        print(exc)
        return 1
    return 0 if all(item["status"] == "ok" for item in output["results"]) else 1
