"""Human-readable Markdown report for a single evaluation run."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _fmt_number(value: Any, digits: int = 0) -> str:
    if value is None:
        return "n/a"
    if digits == 0:
        return f"{value:,.0f}"
    return f"{value:,.{digits}f}"


def build_run_report(summary: dict[str, Any]) -> str:
    """Build the Markdown report stored as report.md beside a run."""
    lines: list[str] = []
    settings = summary["settings"]
    lines.append(f"# Evaluation run: {summary['run_id']}")
    lines.append("")
    lines.append(f"- Created: {summary['created_at']}")
    lines.append(f"- Runtime: {summary['runtime']['llama_server']}")
    lines.append(
        "- Settings: "
        f"temperature={settings['temperature']}, seed={settings['seed']}, "
        f"reasoning_effort={settings['reasoning_effort']}, "
        f"max_tokens={settings['max_tokens']}, ctx_size={settings['ctx_size']}, "
        f"parallel={settings['parallel']}"
    )
    lines.append(
        f"- Cases: {summary['cases_count']} "
        f"(`{Path(summary['cases_file']).name}`, sha256 `{summary['cases_sha256'][:12]}`)"
    )
    lines.append(f"- Baseline config: `{summary['baseline']}`")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(
        "| Config | Valid | Expected match | Tool selection | Arguments | No-tool | Same as baseline | Invalid | Model MiB | KV+state MiB | Peak RSS MiB | Wall tok/s |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, config in summary["configs"].items():
        metrics = config["metrics"]
        memory = config.get("memory") or {}
        comparison = config.get("baseline_comparison") or {}
        agreement = metrics["argument_agreement"]
        total = metrics["cases_total"]
        lines.append(
            "| {name} | {valid}/{total} | {expected}/{total} | {tm}/{tt} | {arg} | {nt}/{ntt} | {same}/{total} | {invalid} | {model} | {kv} | {rss} | {tps} |".format(
                name=name,
                valid=metrics["valid_outputs"],
                total=total,
                expected=metrics["expected_match"]["match"],
                tm=metrics["tool_selection"]["match"],
                tt=metrics["expected_tool_cases"],
                arg=(
                    f"{agreement['match_cases']}/{agreement['compared_cases']}"
                    if agreement["compared_cases"]
                    else "n/a"
                ),
                nt=metrics["no_tool_decisions"]["correct_no_tool"],
                ntt=metrics["no_tool_cases"],
                same=comparison.get("same", "n/a"),
                invalid=metrics["invalid_outputs"],
                model=_fmt_number(memory.get("model_mib")),
                kv=_fmt_number(memory.get("total_state_mib"), 1),
                rss=_fmt_number(memory.get("rss_peak_mib")),
                tps=_fmt_number(metrics["usage"]["completion_tokens_per_s"], 1),
            )
        )
    lines.append("")
    lines.append("## By category")
    lines.append("")
    lines.append(
        "| Config | Category | Cases | Expected match | Valid | Same as baseline | Invalid |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for name, config in summary["configs"].items():
        for category, values in (config.get("by_category") or {}).items():
            lines.append(
                "| {name} | {category} | {cases} | {match} | {valid} | {same} | {invalid} |".format(
                    name=name,
                    category=category,
                    cases=values["cases"],
                    match=values["expected_match"],
                    valid=values["valid"],
                    same=values["same_as_baseline"],
                    invalid=values["invalid"],
                )
            )
    lines.append("")
    lines.append("## Configurations")
    lines.append("")
    for name, config in summary["configs"].items():
        lines.append(
            f"- `{name}`: {config.get('description', '')} "
            f"(model `{config.get('model')}`, KV `{config.get('kv_type')}`, "
            f"{_fmt_number(config.get('model_file_bytes') / (1024 * 1024) if config.get('model_file_bytes') else None)} MiB file)"
        )
    lines.append("")
    lines.append("## Memory")
    lines.append("")
    lines.append(
        "Model, context, compute and KV figures come from llama.cpp's startup memory breakdown. "
        "RSS is sampled from `ps` during the run and can undercount Metal/unified allocations depending on page residency."
    )
    lines.append("")
    lines.append(
        "| Config | Model MiB | Context MiB | Compute MiB | KV cache MiB | Recurrent MiB | RSS after load MiB | Peak RSS MiB |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for name, config in summary["configs"].items():
        memory = config.get("memory") or {}
        lines.append(
            "| {name} | {model} | {context} | {compute} | {kv} | {rec} | {rss_load} | {rss_peak} |".format(
                name=name,
                model=_fmt_number(memory.get("model_mib")),
                context=_fmt_number(memory.get("context_mib")),
                compute=_fmt_number(memory.get("compute_mib")),
                kv=_fmt_number(memory.get("kv_cache_mib"), 1),
                rec=_fmt_number(memory.get("recurrent_state_mib"), 1),
                rss_load=_fmt_number(memory.get("rss_after_load_mib")),
                rss_peak=_fmt_number(memory.get("rss_peak_mib")),
            )
        )
    lines.append("")
    lines.append("## Differences from baseline")
    lines.append("")
    any_differences = False
    for name, config in summary["configs"].items():
        if name == summary["baseline"]:
            continue
        comparison = config.get("baseline_comparison") or {}
        differences = comparison.get("different_cases") or []
        if differences:
            any_differences = True
            lines.append(f"### `{name}`")
            lines.append("")
            for item in differences:
                lines.append(
                    f"- `{item['case_id']}`: baseline={item['baseline']} | current={item['current']}"
                )
            lines.append("")
    if not any_differences:
        lines.append("No differences from the baseline were found.")
        lines.append("")
    lines.append("## Invalid outputs")
    lines.append("")
    any_invalid = False
    for name, config in summary["configs"].items():
        for case_id, case in config["cases"].items():
            if not case.get("valid"):
                any_invalid = True
                reasons = ", ".join(case.get("invalid_reasons") or [])
                lines.append(
                    f"- `{name}` / `{case_id}`: {case.get('decision')} ({reasons})"
                )
    if not any_invalid:
        lines.append("No invalid outputs.")
    lines.append("")
    return "\n".join(lines)
