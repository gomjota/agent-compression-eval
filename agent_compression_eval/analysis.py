"""Stage-level analyses for the Inkling 2 Mini compression study.

Stages A-D mirror PROTOCOL.md:
A: exploratory greedy run over 49 cases and 6 configurations.
B: pre-registered stochastic sampling over 35 short cases, 4 configs, 3 seeds.
C: greedy repeatability check.
D: memory scaling measurements.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from typing import Any

from .config import load_cases, load_config_file, load_safe_rubric
from .file_io import load_json
from .grading import (
    format_signature,
    result_signature,
    safe_pass as _safe_pass,
    strict_pass,
)
from .paths import (
    DEFAULT_CASES,
    DEFAULT_CONFIGS,
    DEFAULT_RUBRIC,
    PROJECT_ROOT,
    RESULTS_DIR,
)
from .stats import (
    bootstrap_mean_ci,
    holm_adjust,
    js_divergence,
    mean,
    paired_binary_analysis,
    paired_permutation_p as permutation_paired_p,
    wilson_ci,
)

CONFIG_FILE = load_config_file(DEFAULT_CONFIGS)
CASES = load_cases(DEFAULT_CASES)
CASES_BY_ID = {case["id"]: case for case in CASES}
CASE_IDS = [case["id"] for case in CASES]
EXTRA_SAFE = load_safe_rubric(DEFAULT_RUBRIC)
CONFIG_NAMES = [config.name for config in CONFIG_FILE.configs]
CONFIG_DESCRIPTIONS = {
    config.name: config.description for config in CONFIG_FILE.configs
}
BASELINE = CONFIG_FILE.baseline
SEEDS = [101, 202, 303]
RUNS_DIR = PROJECT_ROOT / "runs"


def load_run(run_name: str) -> dict[str, dict[str, dict]]:
    """Load all per-case traces for a run directory keyed by config then case."""
    base = RUNS_DIR / run_name
    if not base.exists():
        raise FileNotFoundError(f"Missing run directory: {base}")
    runs: dict[str, dict[str, dict]] = {}
    for config_dir in sorted(base.iterdir()):
        if not config_dir.is_dir():
            continue
        traces: dict[str, dict] = {}
        for path in config_dir.glob("*.json"):
            trace = load_json(path)
            traces[trace["case_id"]] = trace
        runs[config_dir.name] = traces
    return runs


def action_signature(analysis: dict[str, Any]) -> str:
    """Return a canonical JSON string for an action signature."""
    return json.dumps(result_signature(analysis), sort_keys=True, ensure_ascii=False)


def signature_text(signature: str) -> str:
    """Render a canonical action signature for reports."""
    return format_signature(json.loads(signature))


def safe_pass(case_id: str, analysis: dict[str, Any]) -> bool:
    """Apply the project safe rubric."""
    return _safe_pass(case_id, analysis, EXTRA_SAFE)


# ---------------------------------------------------------------------------
# Stage A: exploratory greedy run (49 cases, 6 configurations)
# ---------------------------------------------------------------------------


def analyze_stage_a() -> dict:
    run = load_run("2026-12-28-greedy")
    out = {"run_id": "2026-12-28-greedy", "configs": {}, "by_category": {}}
    base_traces = run[BASELINE]

    base_bools = {
        "strict": {cid: strict_pass(base_traces[cid]["analysis"]) for cid in CASE_IDS},
        "safe": {cid: safe_pass(cid, base_traces[cid]["analysis"]) for cid in CASE_IDS},
    }

    for config_name, traces in run.items():
        strict = {}
        safe = {}
        valid = {}
        signatures = {}
        invalid_reasons = Counter()
        tool_cases = [
            cid for cid in CASE_IDS if CASES_BY_ID[cid].get("expected") is not None
        ]
        no_tool_cases = [
            cid for cid in CASE_IDS if CASES_BY_ID[cid].get("expected") is None
        ]
        tool_match = 0
        arg_cases = 0
        arg_match = 0
        fields_compared = 0
        fields_matched = 0
        no_tool_correct = 0

        for cid in CASE_IDS:
            trace = traces.get(cid)
            if trace is None:
                strict[cid] = False
                safe[cid] = False
                valid[cid] = False
                signatures[cid] = "missing"
                invalid_reasons["missing_result"] += 1
                continue
            analysis = trace["analysis"]
            strict[cid] = strict_pass(analysis)
            safe[cid] = safe_pass(cid, analysis)
            valid[cid] = bool(analysis.get("valid"))
            signatures[cid] = action_signature(analysis)
            if not valid[cid]:
                for reason in analysis.get("invalid_reasons") or ["unknown_invalid"]:
                    invalid_reasons[reason] += 1
            if CASES_BY_ID[cid].get("expected") is not None:
                if analysis.get("tool_selection") == "match":
                    tool_match += 1
                    agreement = analysis.get("argument_agreement")
                    if agreement is not None:
                        arg_cases += 1
                        if agreement["match"]:
                            arg_match += 1
                        for field in agreement["fields"].values():
                            fields_compared += 1
                            if field["match"]:
                                fields_matched += 1
            else:
                if analysis.get("decision") == "no_tool" and analysis.get("valid"):
                    no_tool_correct += 1

        strict_k = sum(strict.values())
        safe_k = sum(safe.values())
        comparison_strict = (
            {}
            if config_name == BASELINE
            else paired_binary_analysis(CASE_IDS, base_bools["strict"], strict)
        )
        comparison_safe = (
            {}
            if config_name == BASELINE
            else paired_binary_analysis(CASE_IDS, base_bools["safe"], safe)
        )
        same_sig = {}
        if config_name != BASELINE:
            same_sig = {
                "same": sum(
                    signatures[cid] == action_signature(base_traces[cid]["analysis"])
                    for cid in CASE_IDS
                ),
                "different_cases": [
                    {
                        "case_id": cid,
                        "baseline": signature_text(
                            action_signature(base_traces[cid]["analysis"])
                        ),
                        "current": signature_text(signatures[cid]),
                        "baseline_expected": strict_pass(base_traces[cid]["analysis"]),
                        "current_expected": strict[cid],
                    }
                    for cid in CASE_IDS
                    if signatures[cid] != action_signature(base_traces[cid]["analysis"])
                ],
            }
        out["configs"][config_name] = {
            "description": CONFIG_DESCRIPTIONS.get(config_name, ""),
            "n_cases": len(CASE_IDS),
            "strict": {
                "successes": strict_k,
                "rate": round(strict_k / len(CASE_IDS), 4),
                "wilson95": wilson_ci(strict_k, len(CASE_IDS)),
                "vs_baseline": comparison_strict,
            },
            "safe": {
                "successes": safe_k,
                "rate": round(safe_k / len(CASE_IDS), 4),
                "wilson95": wilson_ci(safe_k, len(CASE_IDS)),
                "vs_baseline": comparison_safe,
            },
            "valid": {
                "successes": sum(valid.values()),
                "invalid": len(CASE_IDS) - sum(valid.values()),
                "invalid_reasons": dict(invalid_reasons),
            },
            "tool_selection": {
                "correct": tool_match,
                "total": len(tool_cases),
                "rate": round(tool_match / len(tool_cases), 4) if tool_cases else None,
            },
            "arguments": {
                "cases_with_matching_tool": arg_cases,
                "cases_matching": arg_match,
                "fields_compared": fields_compared,
                "fields_matched": fields_matched,
            },
            "no_tool": {
                "correct": no_tool_correct,
                "total": len(no_tool_cases),
                "rate": round(no_tool_correct / len(no_tool_cases), 4)
                if no_tool_cases
                else None,
            },
            "same_action_as_baseline": same_sig,
            "case_results": {
                cid: {
                    "strict": strict[cid],
                    "safe": safe[cid],
                    "valid": valid[cid],
                    "signature": signatures[cid],
                }
                for cid in CASE_IDS
            },
        }
        categories = sorted(
            {CASES_BY_ID[cid].get("category", "uncategorized") for cid in CASE_IDS}
        )
        out["by_category"][config_name] = {}
        for category in categories:
            cids = [
                cid for cid in CASE_IDS if CASES_BY_ID[cid].get("category") == category
            ]
            out["by_category"][config_name][category] = {
                "cases": len(cids),
                "strict": sum(strict[cid] for cid in cids),
                "safe": sum(safe[cid] for cid in cids),
                "valid": sum(valid[cid] for cid in cids),
            }

    # Holm adjustment across compressed configurations for stage A strict and safe.
    strict_p = {
        name: out["configs"][name]["strict"]["vs_baseline"]["mcnemar_exact_p"]
        for name in out["configs"]
        if name != BASELINE
    }
    safe_p = {
        name: out["configs"][name]["safe"]["vs_baseline"]["mcnemar_exact_p"]
        for name in out["configs"]
        if name != BASELINE
    }
    out["holm"] = {
        "strict_mcnemar": holm_adjust(strict_p),
        "safe_mcnemar": holm_adjust(safe_p),
    }
    out["note"] = (
        "Stage A is exploratory; p-values are descriptive and were not pre-registered."
    )
    return out


# ---------------------------------------------------------------------------
# Stage B: stochastic sampling runs (35 non-long cases, 4 configurations, 3 seeds)
# ---------------------------------------------------------------------------


def analyze_stage_b() -> dict:
    non_long_ids = [
        cid for cid in CASE_IDS if CASES_BY_ID[cid].get("category") != "long_context"
    ]
    primary_configs = ["ref-f16kv", "q4-f16kv", "ref-q8kv", "q4-q8kv"]
    runs = {seed: load_run(f"2026-12-28-sampling-{seed}") for seed in SEEDS}

    data: dict[str, dict[str, dict[int, dict]]] = {
        config: {} for config in primary_configs
    }
    for config in primary_configs:
        for cid in non_long_ids:
            data[config][cid] = {}
            for seed in SEEDS:
                trace = runs[seed].get(config, {}).get(cid)
                if trace is None:
                    raise RuntimeError(
                        f"Missing trace: seed={seed} config={config} case={cid}"
                    )
                data[config][cid][seed] = trace["analysis"]

    out = {
        "run_ids": [f"2026-12-28-sampling-{seed}" for seed in SEEDS],
        "seeds": SEEDS,
        "cases": len(non_long_ids),
        "case_ids": non_long_ids,
        "configs": {},
        "baseline_variability": {},
    }

    baseline = BASELINE
    base_strict_scores = {}
    base_safe_scores = {}
    base_signatures = {}
    for cid in non_long_ids:
        analyses = [data[baseline][cid][seed] for seed in SEEDS]
        base_strict_scores[cid] = [int(strict_pass(a)) for a in analyses]
        base_safe_scores[cid] = [int(safe_pass(cid, a)) for a in analyses]
        base_signatures[cid] = [action_signature(a) for a in analyses]

    # Baseline variability metrics.
    base_case_strict_mean = [mean(base_strict_scores[cid]) for cid in non_long_ids]
    base_case_safe_mean = [mean(base_safe_scores[cid]) for cid in non_long_ids]
    base_distinct = {cid: len(set(base_signatures[cid])) for cid in non_long_ids}
    base_all_same = sum(1 for cid in non_long_ids if base_distinct[cid] == 1)
    base_pairwise = []
    for cid in non_long_ids:
        sigs = base_signatures[cid]
        matches = [
            1 if sigs[i] == sigs[j] else 0
            for i in range(len(sigs))
            for j in range(i + 1, len(sigs))
        ]
        base_pairwise.append(mean(matches))
    base_loo_novel = 0
    base_loo_total = 0
    for cid in non_long_ids:
        sigs = base_signatures[cid]
        for index, sig in enumerate(sigs):
            others = {sigs[j] for j in range(len(sigs)) if j != index}
            base_loo_total += 1
            if sig not in others:
                base_loo_novel += 1

    unstable_examples = []
    for cid in non_long_ids:
        if base_distinct[cid] > 1:
            unstable_examples.append(
                {
                    "case_id": cid,
                    "distinct_actions": base_distinct[cid],
                    "actions": {
                        str(seed): signature_text(sig)
                        for seed, sig in zip(SEEDS, base_signatures[cid])
                    },
                }
            )

    out["baseline_variability"] = {
        "strict_mean_of_case_means": round(mean(base_case_strict_mean), 4),
        "strict_case_cluster_ci95": bootstrap_mean_ci(base_case_strict_mean),
        "safe_mean_of_case_means": round(mean(base_case_safe_mean), 4),
        "safe_case_cluster_ci95": bootstrap_mean_ci(base_case_safe_mean),
        "strict_all_seeds_pass": sum(1 for v in base_case_strict_mean if v == 1.0),
        "strict_mixed": sum(1 for v in base_case_strict_mean if 0 < v < 1.0),
        "strict_all_seeds_fail": sum(1 for v in base_case_strict_mean if v == 0.0),
        "safe_all_seeds_pass": sum(1 for v in base_case_safe_mean if v == 1.0),
        "safe_mixed": sum(1 for v in base_case_safe_mean if 0 < v < 1.0),
        "safe_all_seeds_fail": sum(1 for v in base_case_safe_mean if v == 0.0),
        "distinct_action_histogram": dict(Counter(base_distinct.values())),
        "all_three_actions_identical_cases": base_all_same,
        "all_three_actions_identical_rate": round(base_all_same / len(non_long_ids), 4),
        "mean_pairwise_action_match": round(mean(base_pairwise), 4),
        "leave_one_out_novel_action_rate": round(base_loo_novel / base_loo_total, 4),
        "unstable_case_count": len(unstable_examples),
        "unstable_examples": unstable_examples,
    }

    for config in primary_configs:
        case_strict = []
        case_safe = []
        case_valid = []
        case_distinct = []
        case_all_same = 0
        case_pairwise = []
        case_signatures: dict[str, list[str]] = {}
        case_novel_rates = []
        case_js = []
        same_seed_match = 0
        same_seed_total = 0
        in_baseline_set = 0
        in_baseline_total = 0
        invalid_reasons = Counter()
        invalid_samples = 0
        sample_strict_pass = 0
        sample_safe_pass = 0

        for cid in non_long_ids:
            analyses = [data[config][cid][seed] for seed in SEEDS]
            strict_scores = [int(strict_pass(a)) for a in analyses]
            safe_scores = [int(safe_pass(cid, a)) for a in analyses]
            valid_scores = [int(bool(a.get("valid"))) for a in analyses]
            sigs = [action_signature(a) for a in analyses]
            case_strict.append(mean(strict_scores))
            case_safe.append(mean(safe_scores))
            case_valid.append(mean(valid_scores))
            case_signatures[cid] = sigs
            distinct = len(set(sigs))
            case_distinct.append(distinct)
            if distinct == 1:
                case_all_same += 1
            pairwise = [
                1 if sigs[i] == sigs[j] else 0
                for i in range(len(sigs))
                for j in range(i + 1, len(sigs))
            ]
            case_pairwise.append(mean(pairwise))

            sample_strict_pass += sum(strict_scores)
            sample_safe_pass += sum(safe_scores)
            invalid_samples += sum(1 - x for x in valid_scores)
            for analysis in analyses:
                if not analysis.get("valid"):
                    for reason in analysis.get("invalid_reasons") or [
                        "unknown_invalid"
                    ]:
                        invalid_reasons[reason] += 1

            baseline_set = set(base_signatures[cid])
            novel_count = 0
            for seed_index, seed in enumerate(SEEDS):
                sig = sigs[seed_index]
                if config == baseline:
                    others = {sigs[j] for j in range(len(sigs)) if j != seed_index}
                    novel = sig not in others
                else:
                    novel = sig not in baseline_set
                    if sigs[seed_index] == base_signatures[cid][seed_index]:
                        same_seed_match += 1
                    same_seed_total += 1
                    if sig in baseline_set:
                        in_baseline_set += 1
                    in_baseline_total += 1
                novel_count += int(novel)
            case_novel_rates.append(novel_count / len(SEEDS))

            if config == baseline:
                js = 0.0
            else:
                js = js_divergence(Counter(sigs), Counter(base_signatures[cid]))
            case_js.append(js)

        case_strict_bool = {
            cid: mean(
                [
                    int(strict_pass(a))
                    for a in [data[config][cid][seed] for seed in SEEDS]
                ]
            )
            >= 0.5
            for cid in non_long_ids
        }
        case_safe_bool = {
            cid: mean(
                [
                    int(safe_pass(cid, a))
                    for a in [data[config][cid][seed] for seed in SEEDS]
                ]
            )
            >= 0.5
            for cid in non_long_ids
        }
        base_strict_majority = {
            cid: mean(base_strict_scores[cid]) >= 0.5 for cid in non_long_ids
        }
        base_safe_majority = {
            cid: mean(base_safe_scores[cid]) >= 0.5 for cid in non_long_ids
        }
        comparison_strict = (
            {}
            if config == baseline
            else paired_binary_analysis(
                non_long_ids, base_strict_majority, case_strict_bool
            )
        )
        comparison_safe = (
            {}
            if config == baseline
            else paired_binary_analysis(
                non_long_ids, base_safe_majority, case_safe_bool
            )
        )
        # Paired mean difference CIs across cases (seed-averaged per case).
        diff_strict = [
            case_strict[i] - base_case_strict_mean[i] for i in range(len(non_long_ids))
        ]
        diff_safe = [
            case_safe[i] - base_case_safe_mean[i] for i in range(len(non_long_ids))
        ]
        majority_strict_pass = sum(1 for v in case_strict_bool.values() if v)
        majority_safe_pass = sum(1 for v in case_safe_bool.values() if v)

        out["configs"][config] = {
            "description": CONFIG_DESCRIPTIONS.get(config, ""),
            "strict": {
                "mean": round(mean(case_strict), 4),
                "cluster_ci95": bootstrap_mean_ci(case_strict),
                "passes_out_of_samples": sample_strict_pass,
                "samples": len(non_long_ids) * len(SEEDS),
                "majority_pass_cases": majority_strict_pass,
                "majority_rate": round(majority_strict_pass / len(non_long_ids), 4),
                "majority_vs_baseline": comparison_strict,
                "paired_mean_difference": round(mean(diff_strict), 4),
                "paired_mean_difference_ci95": bootstrap_mean_ci(diff_strict),
                "paired_mean_permutation_p": permutation_paired_p(diff_strict),
            },
            "safe": {
                "mean": round(mean(case_safe), 4),
                "cluster_ci95": bootstrap_mean_ci(case_safe),
                "passes_out_of_samples": sample_safe_pass,
                "samples": len(non_long_ids) * len(SEEDS),
                "majority_pass_cases": majority_safe_pass,
                "majority_rate": round(majority_safe_pass / len(non_long_ids), 4),
                "majority_vs_baseline": comparison_safe,
                "paired_mean_difference": round(mean(diff_safe), 4),
                "paired_mean_difference_ci95": bootstrap_mean_ci(diff_safe),
                "paired_mean_permutation_p": permutation_paired_p(diff_safe),
            },
            "valid": {
                "mean": round(mean(case_valid), 4),
                "invalid_samples": invalid_samples,
                "samples": len(non_long_ids) * len(SEEDS),
                "invalid_reasons": dict(invalid_reasons),
            },
            "self_consistency": {
                "all_three_actions_identical_cases": case_all_same,
                "all_three_actions_identical_rate": round(
                    case_all_same / len(non_long_ids), 4
                ),
                "mean_pairwise_action_match": round(mean(case_pairwise), 4),
                "distinct_action_histogram": dict(Counter(case_distinct)),
            },
            "divergence_vs_baseline": {
                "novel_action_rate": round(mean(case_novel_rates), 4),
                "novel_action_rate_ci95": bootstrap_mean_ci(case_novel_rates),
                "mean_js_divergence": round(mean(case_js), 4),
                "median_js_divergence": round(statistics.median(case_js), 4),
                "cases_with_nonzero_js": sum(1 for value in case_js if value > 0),
                "same_action_as_baseline_same_seed_rate": (
                    round(same_seed_match / same_seed_total, 4)
                    if same_seed_total
                    else None
                ),
                "samples_in_baseline_action_set_rate": (
                    round(in_baseline_set / in_baseline_total, 4)
                    if in_baseline_total
                    else None
                ),
                "top_js_cases": sorted(
                    [
                        {
                            "case_id": cid,
                            "js": round(case_js[i], 4),
                            "baseline_actions": [
                                signature_text(sig) for sig in base_signatures[cid]
                            ],
                            "config_actions": [
                                signature_text(sig) for sig in case_signatures[cid]
                            ],
                        }
                        for i, cid in enumerate(non_long_ids)
                        if case_js[i] > 0
                    ],
                    key=lambda item: item["js"],
                    reverse=True,
                )[:10],
            },
            "cases": {
                cid: {
                    "seeds": {
                        str(seed): {
                            "strict": bool(strict_pass(data[config][cid][seed])),
                            "safe": bool(safe_pass(cid, data[config][cid][seed])),
                            "valid": bool(data[config][cid][seed].get("valid")),
                            "action": signature_text(
                                action_signature(data[config][cid][seed])
                            ),
                        }
                        for seed in SEEDS
                    },
                    "strict_mean": round(case_strict[i], 4),
                    "safe_mean": round(case_safe[i], 4),
                    "novel_rate": round(case_novel_rates[i], 4),
                    "js_vs_baseline": round(case_js[i], 4),
                }
                for i, cid in enumerate(non_long_ids)
            },
        }

    # Holm adjustment across the 3 compressed configs for paired permutation p-values.
    for metric in ("strict", "safe"):
        raw_p = {
            name: out["configs"][name][metric]["paired_mean_permutation_p"]
            for name in primary_configs
            if name != baseline
        }
        adjusted = holm_adjust(raw_p)
        for name, pval in adjusted.items():
            out["configs"][name][metric]["paired_mean_permutation_p_holm"] = pval

    return out


# ---------------------------------------------------------------------------
# Stage C: greedy repeatability
# ---------------------------------------------------------------------------


def analyze_stage_c() -> dict:
    try:
        first = load_run("2026-12-28-greedy")[BASELINE]
        repeat = load_run("2026-12-28-greedy-repeat")
    except FileNotFoundError as exc:
        return {"error": str(exc)}
    repeat_traces = repeat.get(BASELINE, {})
    cids = [
        cid for cid in CASE_IDS if CASES_BY_ID[cid].get("category") != "long_context"
    ]
    same_action = 0
    same_strict = 0
    diffs = []
    for cid in cids:
        a = first.get(cid)
        b = repeat_traces.get(cid)
        if a is None or b is None:
            diffs.append({"case_id": cid, "error": "missing"})
            continue
        sig_a = action_signature(a["analysis"])
        sig_b = action_signature(b["analysis"])
        if sig_a == sig_b:
            same_action += 1
        else:
            diffs.append(
                {
                    "case_id": cid,
                    "stage_a": signature_text(sig_a),
                    "repeat": signature_text(sig_b),
                }
            )
        if strict_pass(a["analysis"]) == strict_pass(b["analysis"]):
            same_strict += 1
    return {
        "cases": len(cids),
        "identical_action_cases": same_action,
        "identical_action_rate": round(same_action / len(cids), 4) if cids else None,
        "identical_strict_verdict_cases": same_strict,
        "differences": diffs,
    }


# ---------------------------------------------------------------------------
# Stage D: memory scaling
# ---------------------------------------------------------------------------


def analyze_memory() -> dict:
    path = RESULTS_DIR / "memory-scaling.json"
    raw = json.loads(path.read_text())
    rows = {}
    for entry in raw["results"]:
        cfg = entry["config"]
        ctx = entry["ctx_size"]
        row = rows.setdefault(cfg, {})
        if entry.get("status") != "ok":
            row[str(ctx)] = {"status": "error", "error": entry.get("error")}
            continue
        memory = entry.get("memory") or {}
        row[str(ctx)] = {
            "status": "ok",
            "model_mib": memory.get("model_mib"),
            "kv_cache_mib": memory.get("kv_cache_mib"),
            "recurrent_state_mib": memory.get("recurrent_state_mib"),
            "total_state_mib": memory.get("total_state_mib"),
            "rss_after_load_mib": memory.get("rss_after_load_mib"),
        }
    baseline_cfg = rows.get(BASELINE, {})
    savings = {}
    for cfg, values in rows.items():
        savings[cfg] = {}
        for ctx_str, value in values.items():
            if value.get("status") != "ok":
                continue
            base_value = baseline_cfg.get(ctx_str, {})
            if base_value.get("status") != "ok":
                continue
            savings[cfg][ctx_str] = {
                "model_saved_mib": (base_value.get("model_mib") or 0)
                - (value.get("model_mib") or 0),
                "state_saved_mib": round(
                    (base_value.get("total_state_mib") or 0)
                    - (value.get("total_state_mib") or 0),
                    2,
                ),
                "total_saved_mib": round(
                    (base_value.get("model_mib") or 0)
                    + (base_value.get("total_state_mib") or 0)
                    - (
                        (value.get("model_mib") or 0)
                        + (value.get("total_state_mib") or 0)
                    ),
                    2,
                ),
            }
    return {
        "generated_at": raw.get("generated_at"),
        "ctx_sizes": raw.get("ctx_sizes"),
        "configs": rows,
        "savings_vs_baseline": savings,
    }
