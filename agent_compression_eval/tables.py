"""Markdown table generation for the study analysis."""

from __future__ import annotations


def pct(value) -> str:
    return f"{100 * value:.1f}%" if value is not None else "n/a"


def build_tables(
    stage_a: dict,
    stage_b: dict,
    stage_c: dict,
    memory: dict,
    *,
    config_names: list[str],
    baseline: str,
) -> str:
    lines = []
    lines.append("# Generated tables: Inkling 2 Mini compression study")
    lines.append("")
    n_cases_a = next(iter(stage_a["configs"].values()))["n_cases"]
    n_configs_a = len(stage_a["configs"])
    lines.append(
        f"## Stage A: greedy run ({n_cases_a} cases, {n_configs_a} configurations)"
    )
    lines.append("")
    lines.append(
        "| Config | Strict | Strict 95% CI | Safe | Safe 95% CI | Tool | Args | No-tool | Invalid | Same action as baseline |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for name in config_names:
        item = stage_a["configs"].get(name)
        if item is None:
            continue
        strict = item["strict"]
        safe = item["safe"]
        tool = item["tool_selection"]
        arg = item["arguments"]
        no_tool = item["no_tool"]
        same = item["same_action_as_baseline"]
        same_text = (
            f"{same['same']}/{item['n_cases']}"
            if isinstance(same, dict) and "same" in same
            else f"{item['n_cases']}/{item['n_cases']}"
        )
        lines.append(
            "| {name} | {sk}/{n} ({sr}) | {sci} | {fk}/{n} ({fr}) | {fci} | {tk}/{tt} | {am}/{af} fields | {nk}/{nt} | {inv} | {same} |".format(
                name=name,
                sk=strict["successes"],
                n=item["n_cases"],
                sr=pct(strict["rate"]),
                sci="[{:.3f}, {:.3f}]".format(*strict["wilson95"]),
                fk=safe["successes"],
                fr=pct(safe["rate"]),
                fci="[{:.3f}, {:.3f}]".format(*safe["wilson95"]),
                tk=tool["correct"],
                tt=tool["total"],
                am=arg["fields_matched"],
                af=arg["fields_compared"],
                nk=no_tool["correct"],
                nt=no_tool["total"],
                inv=item["valid"]["invalid"],
                same=same_text,
            )
        )
    lines.append("")
    lines.append("### Stage A by category (strict / safe pass counts)")
    lines.append("")
    categories = list(next(iter(stage_a["by_category"].values())).keys())
    lines.append("| Config | " + " | ".join(categories) + " |")
    lines.append("|---" * (len(categories) + 1) + "|")
    for name in config_names:
        if name not in stage_a["by_category"]:
            continue
        cells = []
        for category in categories:
            item = stage_a["by_category"][name].get(category, {})
            cells.append(
                f"{item.get('strict', 0)}/{item.get('cases', 0)} ({item.get('safe', 0)} safe)"
            )
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    seeds = stage_b.get("seeds", [])
    n_seeds = len(seeds)
    n_cases_b = stage_b["cases"]
    lines.append(
        f"## Stage B: stochastic sampling ({n_cases_b} non-long cases, {n_seeds} seeds, temperature 1.0)"
    )
    lines.append("")
    distinct_headers = "/".join(str(i) for i in range(1, n_seeds + 1))
    lines.append(
        f"| Config | Strict mean | 95% CI | Safe mean | 95% CI | Majority strict | Majority safe | All-{n_seeds}-same | Pairwise match | Distinct actions ({distinct_headers}) | Novel action rate | Mean JS vs baseline | Invalid samples |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in stage_b["configs"]:
        item = stage_b["configs"][name]
        strict = item["strict"]
        safe = item["safe"]
        cons = item["self_consistency"]
        div = item["divergence_vs_baseline"]
        hist = cons["distinct_action_histogram"]
        hist_text = "/".join(
            str(hist.get(str(i), hist.get(i, 0))) for i in range(1, n_seeds + 1)
        )
        lines.append(
            "| {name} | {sm} | [{sclo:.3f}, {schi:.3f}] | {fm} | [{fclo:.3f}, {fchi:.3f}] | {ms}/{n} | {mf}/{n} | {same}/{n} | {pm:.3f} | {hist} | {nov} | {js:.3f} | {inv} |".format(
                name=name,
                sm=pct(strict["mean"]),
                sclo=strict["cluster_ci95"][0],
                schi=strict["cluster_ci95"][1],
                fm=pct(safe["mean"]),
                fclo=safe["cluster_ci95"][0],
                fchi=safe["cluster_ci95"][1],
                ms=strict["majority_pass_cases"],
                n=stage_b["cases"],
                mf=safe["majority_pass_cases"],
                same=cons["all_three_actions_identical_cases"],
                pm=cons["mean_pairwise_action_match"],
                hist=hist_text,
                nov=pct(div["novel_action_rate"]),
                js=div["mean_js_divergence"],
                inv=item["valid"]["invalid_samples"],
            )
        )
    lines.append("")
    baseline_var = stage_b["baseline_variability"]
    lines.append(
        "Baseline variability: all-{}-same actions {}/{}, mean pairwise match {:.3f}, "
        "distinct action histogram {}, leave-one-out novel action rate {}, strict mixed cases {}, safe mixed cases {}.".format(
            n_seeds,
            baseline_var["all_three_actions_identical_cases"],
            stage_b["cases"],
            baseline_var["mean_pairwise_action_match"],
            baseline_var["distinct_action_histogram"],
            pct(baseline_var["leave_one_out_novel_action_rate"]),
            baseline_var["strict_mixed"],
            baseline_var["safe_mixed"],
        )
    )
    lines.append("")
    lines.append("### Stage B paired comparisons vs baseline")
    lines.append("")
    lines.append(
        "| Config | Strict diff | 95% CI | Perm p | Holm p | Improved / worsened (majority McNemar) | Safe diff | 95% CI | Perm p | Holm p | Improved / worsened (majority McNemar) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for name in stage_b["configs"]:
        if name == baseline:
            continue
        item = stage_b["configs"][name]
        strict = item["strict"]
        safe = item["safe"]
        lines.append(
            "| {name} | {sd:+.1%} | [{sdl:+.3f}, {sdh:+.3f}] | {sp:.4f} | {sph:.4f} | {si}/{sw} | {fd:+.1%} | [{fdl:+.3f}, {fdh:+.3f}] | {fp:.4f} | {fph:.4f} | {fi}/{fw} |".format(
                name=name,
                sd=strict["paired_mean_difference"],
                sdl=strict["paired_mean_difference_ci95"][0],
                sdh=strict["paired_mean_difference_ci95"][1],
                sp=strict["paired_mean_permutation_p"],
                sph=strict.get("paired_mean_permutation_p_holm", float("nan")),
                si=strict["majority_vs_baseline"].get("improved_cases", 0),
                sw=strict["majority_vs_baseline"].get("worsened_cases", 0),
                fd=safe["paired_mean_difference"],
                fdl=safe["paired_mean_difference_ci95"][0],
                fdh=safe["paired_mean_difference_ci95"][1],
                fp=safe["paired_mean_permutation_p"],
                fph=safe.get("paired_mean_permutation_p_holm", float("nan")),
                fi=safe["majority_vs_baseline"].get("improved_cases", 0),
                fw=safe["majority_vs_baseline"].get("worsened_cases", 0),
            )
        )
    lines.append("")
    lines.append("## Stage C: greedy repeatability")
    lines.append("")
    if "error" in stage_c:
        lines.append(f"Not available: {stage_c['error']}")
    else:
        lines.append(
            f"- Cases: {stage_c['cases']}, identical actions: {stage_c['identical_action_cases']}/{stage_c['cases']} ({pct(stage_c['identical_action_rate'])}), identical strict verdicts: {stage_c['identical_strict_verdict_cases']}/{stage_c['cases']}."
        )
        if stage_c["differences"]:
            lines.append("- Differences:")
            for item in stage_c["differences"]:
                lines.append(f"  - `{item['case_id']}`: {item}")
    lines.append("")
    lines.append("## Stage D: memory scaling (MiB, llama.cpp allocation breakdown)")
    lines.append("")
    if "error" in memory:
        lines.append(f"Memory scaling not available: {memory['error']}")
        lines.append("")
        return "\n".join(lines)
    ctx_sizes = memory.get("ctx_sizes") or []
    lines.append("| Config | " + " | ".join(f"ctx {ctx}" for ctx in ctx_sizes) + " |")
    lines.append("|---" * (len(ctx_sizes) + 1) + "|")
    for name in config_names:
        if name not in memory["configs"]:
            continue
        cells = []
        for ctx in ctx_sizes:
            item = memory["configs"][name].get(str(ctx), {})
            if item.get("status") == "ok":
                cells.append(
                    f"model {item['model_mib']} + state {item['total_state_mib']:.1f}"
                )
            else:
                cells.append("error")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("### Memory saved vs baseline (weights + state, MiB)")
    lines.append("")
    lines.append("| Config | " + " | ".join(f"ctx {ctx}" for ctx in ctx_sizes) + " |")
    lines.append("|---" * (len(ctx_sizes) + 1) + "|")
    for name in config_names:
        if name not in memory["savings_vs_baseline"]:
            continue
        cells = []
        for ctx in ctx_sizes:
            item = memory["savings_vs_baseline"][name].get(str(ctx))
            if item:
                baseline_total = (
                    memory["configs"][baseline][str(ctx)]["model_mib"]
                    + memory["configs"][baseline][str(ctx)]["total_state_mib"]
                )
                cells.append(
                    f"{item['total_saved_mib']:.1f} ({pct(item['total_saved_mib'] / baseline_total)})"
                )
            else:
                cells.append("n/a")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)
