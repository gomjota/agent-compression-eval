"""Run evaluation configurations against a JSON case set with llama-server."""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .config import (
    ConfigFile,
    EvaluationSettings,
    ModelConfiguration,
    load_cases,
    load_config_file,
)
from .file_io import safe_name, sha256_file, utc_now, write_json
from .grading import analyze_response, format_signature, result_signature
from .metrics import (
    compare_to_baseline,
    compute_category_metrics,
    compute_metrics,
)
from .paths import (
    DEFAULT_CASES,
    DEFAULT_CONFIGS,
    DEFAULT_OUTPUT,
)
from .reporting import build_run_report
from .server import (
    RssSampler,
    build_payload,
    build_server_command,
    llama_version,
    parse_llama_memory,
    post_chat,
    rss_mib,
    start_server,
    stop_server,
)


def _run_config(
    config: ModelConfiguration,
    settings: EvaluationSettings,
    cases: list[dict[str, Any]],
    run_dir: Path,
) -> tuple[dict[str, dict], dict[str, Any]]:
    """Execute all cases for one configuration and return results/memory."""
    config_dir = run_dir / config.name
    config_dir.mkdir(parents=True, exist_ok=True)
    log_path = config_dir / "server.log"
    model_path = Path(settings.models_dir) / config.model
    command = build_server_command(settings.llama_server, model_path, config, settings)

    process = None
    log_file = None
    sampler = None
    rss_after_load = None
    results: dict[str, dict] = {}
    try:
        process, log_file = start_server(
            command, log_path, settings.port, settings.server_start_timeout_s
        )
        rss_after_load = rss_mib(process.pid)
        sampler = RssSampler(process.pid)
        sampler.start()
        url = f"http://127.0.0.1:{settings.port}/v1/chat/completions"
        for case in cases:
            case_id = case["id"]
            payload = build_payload(case, settings)
            started = time.time()
            response, error = post_chat(url, payload, settings.request_timeout_s)
            duration = round(time.time() - started, 3)
            analysis = analyze_response(case, response, error)
            usage = response.get("usage") if isinstance(response, dict) else None
            trace = {
                "case_id": case_id,
                "config": config.name,
                "run_id": settings.run_id,
                "request": payload,
                "duration_s": duration,
                "usage": usage,
                "finish_reason": analysis.get("finish_reason"),
                "response": response,
                "error": error,
                "analysis": analysis,
            }
            write_json(config_dir / f"{safe_name(case_id)}.json", trace)
            results[case_id] = {
                "analysis": analysis,
                "duration_s": duration,
                "usage": usage,
                "error": error,
            }
            print(
                f"  [{config.name}] {case_id}: "
                f"{analysis['decision']} ({analysis['expected_verdict']}) {duration:.1f}s",
                flush=True,
            )
    finally:
        if sampler is not None:
            sampler.stop()
        if process is not None:
            stop_server(process, log_file)
        elif log_file is not None:
            log_file.close()

    log_text = (
        log_path.read_text(encoding="utf-8", errors="replace")
        if log_path.exists()
        else ""
    )
    memory = parse_llama_memory(log_text)
    memory["rss_after_load_mib"] = rss_after_load
    samples = sampler.samples if sampler else []
    memory["rss_peak_mib"] = max(samples) if samples else None
    memory["rss_final_mib"] = samples[-1] if samples else None
    memory["rss_samples"] = len(samples)
    return results, memory


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agent_compression_eval evaluate",
        description="Evaluate compressed Inkling 2 Mini configurations on tool-call cases.",
    )
    parser.add_argument("--configs", type=Path, default=DEFAULT_CONFIGS)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--label", default=None)
    parser.add_argument("--only", nargs="+", default=None, help="Config names to run")
    parser.add_argument("--case-ids", nargs="+", default=None)
    parser.add_argument("--include-categories", nargs="+", default=None)
    parser.add_argument("--exclude-categories", nargs="+", default=None)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument(
        "--llama-server", default=os.environ.get("LLAMA_SERVER", "llama-server")
    )
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--ctx-size", type=int, default=None)
    parser.add_argument("--ngl", type=int, default=None)
    parser.add_argument("--parallel", type=int, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--server-start-timeout", type=float, default=180.0)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    return parser


def _resolve_settings(
    args: argparse.Namespace, config_file: ConfigFile
) -> EvaluationSettings:
    defaults = config_file.defaults
    temperature = args.temperature
    top_k = args.top_k if args.top_k is not None else (1 if temperature == 0 else 40)
    return EvaluationSettings(
        run_id="",
        models_dir=os.path.expanduser(args.models_dir or config_file.models_dir),
        llama_server=args.llama_server,
        reasoning_effort=args.reasoning_effort
        or defaults.get("reasoning_effort", "low"),
        temperature=temperature,
        top_k=top_k,
        seed=args.seed if args.seed is not None else defaults.get("seed", 42),
        max_tokens=args.max_tokens
        if args.max_tokens is not None
        else defaults.get("max_tokens", 2048),
        ctx_size=args.ctx_size
        if args.ctx_size is not None
        else defaults.get("ctx_size", 8192),
        ngl=args.ngl if args.ngl is not None else defaults.get("ngl", 99),
        parallel=args.parallel
        if args.parallel is not None
        else defaults.get("parallel", 1),
        port=args.port if args.port is not None else defaults.get("port", 8090),
        server_start_timeout_s=args.server_start_timeout,
        request_timeout_s=args.request_timeout,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for an evaluation run."""
    args = _build_parser().parse_args(argv)
    config_file = load_config_file(args.configs)
    try:
        cases = load_cases(args.cases)
    except (ValueError, OSError) as exc:
        print(f"Invalid cases file: {exc}", file=sys.stderr)
        return 1

    if args.case_ids:
        wanted_cases = set(args.case_ids)
        cases = [case for case in cases if case["id"] in wanted_cases]
        if not cases:
            print("No cases matched --case-ids", file=sys.stderr)
            return 1
    if args.include_categories or args.exclude_categories:
        include = set(args.include_categories or [])
        exclude = set(args.exclude_categories or [])
        cases = [
            case
            for case in cases
            if (not include or case.get("category") in include)
            and case.get("category") not in exclude
        ]
        if not cases:
            print("No cases left after category filtering", file=sys.stderr)
            return 1

    selected = list(config_file.configs)
    if args.only:
        wanted = set(args.only)
        selected = [cfg for cfg in config_file.configs if cfg.name in wanted]
        missing_names = wanted - {cfg.name for cfg in selected}
        if missing_names:
            print(
                f"Unknown config(s): {', '.join(sorted(missing_names))}",
                file=sys.stderr,
            )
            return 1
    if not selected:
        print("No configs selected", file=sys.stderr)
        return 1

    settings_base = _resolve_settings(args, config_file)
    missing_models = [
        f"{config.name}: {Path(settings_base.models_dir) / config.model}"
        for config in selected
        if not (Path(settings_base.models_dir) / config.model).exists()
    ]
    if missing_models:
        print("Missing model file(s):", file=sys.stderr)
        for line in missing_models:
            print(f"  {line}", file=sys.stderr)
        return 1

    default_label = (
        "greedy" if settings_base.temperature == 0 else f"t{settings_base.temperature}"
    )
    run_id = args.run_id or f"{time.strftime('%Y-%m-%d')}-{args.label or default_label}"
    output_root = Path(args.out).expanduser().resolve()
    run_dir = output_root / run_id
    if run_dir.exists():
        run_id = f"{run_id}-{time.strftime('%H%M%S')}"
        run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    settings = replace(settings_base, run_id=run_id)
    baseline_name = args.baseline or config_file.baseline
    cases_by_id = {case["id"]: case for case in cases}
    case_ids = [case["id"] for case in cases]
    server_version = llama_version(settings.llama_server)

    print(f"Run: {run_id}")
    print(f"Output: {run_dir}")
    print(f"Runtime: {server_version}")
    print(
        f"Settings: temperature={settings.temperature}, seed={settings.seed}, "
        f"reasoning_effort={settings.reasoning_effort}, max_tokens={settings.max_tokens}, "
        f"ctx_size={settings.ctx_size}, parallel={settings.parallel}"
    )
    print(f"Configs: {', '.join(cfg.name for cfg in selected)}")
    print(f"Cases: {len(cases)}")
    if baseline_name and baseline_name not in {cfg.name for cfg in selected}:
        print(
            f"Warning: baseline '{baseline_name}' is not in the selected configs; "
            "baseline comparison will be skipped.",
            file=sys.stderr,
        )

    all_results: dict[str, dict] = {}
    all_memories: dict[str, dict] = {}
    errors: dict[str, str] = {}
    for config in selected:
        print(f"=== {config.name}: {config.description}", flush=True)
        try:
            results, memory = _run_config(config, settings, cases, run_dir)
            all_results[config.name] = results
            all_memories[config.name] = memory
        except Exception as exc:  # keep other configs running; report at end
            errors[config.name] = str(exc)
            print(f"ERROR [{config.name}]: {exc}", file=sys.stderr, flush=True)

    baseline_results = (
        all_results.get(baseline_name) if baseline_name in all_results else None
    )
    summary_configs: dict[str, dict] = {}
    for config in selected:
        name = config.name
        results = all_results.get(name, {})
        memory = all_memories.get(name, {})
        metrics = compute_metrics(case_ids, results, cases_by_id)
        model_path = Path(settings.models_dir) / config.model
        comparison = None
        per_case_comparison: dict[str, dict] = {}
        if baseline_results is not None:
            if name == baseline_name:
                comparison = {
                    "same": len(case_ids),
                    "different": 0,
                    "different_cases": [],
                }
                per_case_comparison = {
                    case_id: {
                        "same": True,
                        "baseline": format_signature(
                            result_signature(baseline_results[case_id]["analysis"])
                        ),
                        "current": format_signature(
                            result_signature(baseline_results[case_id]["analysis"])
                        ),
                    }
                    for case_id in case_ids
                    if case_id in baseline_results
                }
            else:
                comparison, per_case_comparison = compare_to_baseline(
                    case_ids, results, baseline_results
                )
        cases_summary: dict[str, dict] = {}
        for case_id in case_ids:
            result = results.get(case_id)
            if result is None:
                cases_summary[case_id] = {
                    "valid": False,
                    "decision": "error",
                    "invalid_reasons": ["missing_result"],
                    "calls": [],
                    "expected_verdict": "invalid",
                    "matches_expected": False,
                }
                continue
            analysis = result["analysis"]
            entry = {
                "valid": analysis["valid"],
                "decision": analysis["decision"],
                "finish_reason": analysis.get("finish_reason"),
                "invalid_reasons": analysis["invalid_reasons"],
                "calls": analysis["calls"],
                "tool_selection": analysis["tool_selection"],
                "argument_agreement": analysis["argument_agreement"],
                "expected_verdict": analysis["expected_verdict"],
                "matches_expected": analysis["matches_expected"],
                "duration_s": result.get("duration_s"),
                "usage": result.get("usage"),
            }
            if per_case_comparison and case_id in per_case_comparison:
                entry["baseline_comparison"] = per_case_comparison[case_id]
            cases_summary[case_id] = entry
        summary_configs[name] = {
            "description": config.description,
            "model": config.model,
            "model_path": str(model_path),
            "model_file_bytes": model_path.stat().st_size
            if model_path.exists()
            else None,
            "kv_type": config.kv_type,
            "error": errors.get(name),
            "memory": memory,
            "metrics": metrics,
            "by_category": compute_category_metrics(
                case_ids, results, cases_by_id, per_case_comparison or None
            ),
            "baseline_comparison": comparison,
            "cases": cases_summary,
        }

    summary = {
        "run_id": run_id,
        "created_at": utc_now(),
        "runtime": {"llama_server": server_version},
        "settings": {
            "models_dir": settings.models_dir,
            "reasoning_effort": settings.reasoning_effort,
            "temperature": settings.temperature,
            "top_k": settings.top_k,
            "seed": settings.seed,
            "max_tokens": settings.max_tokens,
            "ctx_size": settings.ctx_size,
            "ngl": settings.ngl,
            "parallel": settings.parallel,
            "port": settings.port,
        },
        "cases_file": str(Path(args.cases).resolve()),
        "cases_sha256": sha256_file(args.cases),
        "cases_count": len(case_ids),
        "case_filters": {
            "case_ids": args.case_ids,
            "include_categories": args.include_categories,
            "exclude_categories": args.exclude_categories,
        },
        "configs_file": str(Path(args.configs).resolve()),
        "configs_sha256": sha256_file(args.configs),
        "baseline": baseline_name,
        "configs": summary_configs,
    }
    write_json(run_dir / "summary.json", summary)
    (run_dir / "report.md").write_text(build_run_report(summary), encoding="utf-8")
    print("")
    print(f"Saved summary: {run_dir / 'summary.json'}")
    print(f"Saved report: {run_dir / 'report.md'}")
    if errors:
        print("Config errors:", file=sys.stderr)
        for name, error in errors.items():
            print(f"  {name}: {error}", file=sys.stderr)
        return 1
    return 0
