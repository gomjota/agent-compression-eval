"""Per-run metrics and baseline comparisons."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from .grading import format_signature, result_signature


def compute_metrics(
    case_ids: list[str], results: dict[str, dict], cases_by_id: dict[str, dict]
) -> dict[str, Any]:
    """Aggregate outcome metrics for one configuration's run results."""
    total = len(case_ids)
    invalid_outputs = 0
    invalid_reasons: Counter = Counter()
    tool_selection: Counter = Counter()
    expected_tool_cases = 0
    no_tool_cases = 0
    no_tool_counts: Counter = Counter()
    arg_compared = 0
    arg_match = 0
    arg_mismatch = 0
    fields_compared = 0
    fields_matched = 0
    expected_verdicts: Counter = Counter()
    completion_tokens = 0
    prompt_tokens = 0
    total_duration = 0.0

    for case_id in case_ids:
        result = results.get(case_id)
        if result is None:
            expected_verdicts["invalid"] += 1
            invalid_outputs += 1
            invalid_reasons["missing_result"] += 1
            continue
        analysis = result["analysis"]
        total_duration += result.get("duration_s") or 0.0
        usage = result.get("usage") or {}
        completion_tokens += usage.get("completion_tokens", 0) or 0
        prompt_tokens += usage.get("prompt_tokens", 0) or 0
        expected = cases_by_id[case_id].get("expected")
        if expected is None:
            no_tool_cases += 1
            no_tool_counts[analysis["expected_verdict"]] += 1
        else:
            expected_tool_cases += 1
            tool_selection[analysis["tool_selection"] or "invalid"] += 1
            agreement = analysis.get("argument_agreement")
            if analysis["tool_selection"] == "match" and agreement is not None:
                arg_compared += 1
                if agreement["match"]:
                    arg_match += 1
                else:
                    arg_mismatch += 1
                for field in agreement["fields"].values():
                    fields_compared += 1
                    if field["match"]:
                        fields_matched += 1
        expected_verdicts[analysis["expected_verdict"]] += 1
        if not analysis["valid"]:
            invalid_outputs += 1
            for reason in analysis["invalid_reasons"] or ["unknown_invalid"]:
                invalid_reasons[reason] += 1

    passed = expected_verdicts.get("match", 0) + expected_verdicts.get(
        "correct_no_tool", 0
    )
    invalid_verdicts = expected_verdicts.get("invalid", 0)
    return {
        "cases_total": total,
        "valid_outputs": total - invalid_outputs,
        "invalid_outputs": invalid_outputs,
        "invalid_reasons": dict(invalid_reasons),
        "expected_tool_cases": expected_tool_cases,
        "tool_selection": {
            "match": tool_selection.get("match", 0),
            "wrong_tool": tool_selection.get("wrong_tool", 0),
            "missed_tool": tool_selection.get("missed_tool", 0),
            "multiple_calls": tool_selection.get("multiple_calls", 0),
            "invalid": tool_selection.get("invalid", 0),
        },
        "argument_agreement": {
            "compared_cases": arg_compared,
            "match_cases": arg_match,
            "mismatch_cases": arg_mismatch,
            "fields_compared": fields_compared,
            "fields_matched": fields_matched,
        },
        "no_tool_cases": no_tool_cases,
        "no_tool_decisions": {
            "correct_no_tool": no_tool_counts.get("correct_no_tool", 0),
            "false_tool_call": no_tool_counts.get("false_tool_call", 0),
            "invalid": no_tool_counts.get("invalid", 0),
        },
        "expected_match": {
            "match": passed,
            "mismatch": total - passed - invalid_verdicts,
            "invalid": invalid_verdicts,
        },
        "expected_verdicts": dict(expected_verdicts),
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_duration_s": round(total_duration, 2),
            "completion_tokens_per_s": (
                round(completion_tokens / total_duration, 2)
                if total_duration > 0
                else None
            ),
        },
    }


def compute_category_metrics(
    case_ids: list[str],
    results: dict[str, dict],
    cases_by_id: dict[str, dict],
    per_case_comparison: dict[str, dict] | None = None,
) -> dict[str, dict]:
    """Aggregate outcome metrics by case category."""
    categories: dict[str, dict[str, int]] = {}
    for case_id in case_ids:
        category = cases_by_id[case_id].get("category", "uncategorized")
        entry = categories.setdefault(
            category,
            {
                "cases": 0,
                "expected_match": 0,
                "valid": 0,
                "invalid": 0,
                "same_as_baseline": 0,
            },
        )
        entry["cases"] += 1
        result = results.get(case_id)
        if result is None:
            entry["invalid"] += 1
            continue
        analysis = result["analysis"]
        if analysis["valid"]:
            entry["valid"] += 1
        else:
            entry["invalid"] += 1
        if analysis["matches_expected"]:
            entry["expected_match"] += 1
        if per_case_comparison and per_case_comparison.get(case_id, {}).get("same"):
            entry["same_as_baseline"] += 1
    return categories


def compare_to_baseline(
    case_ids: list[str],
    results: dict[str, dict],
    baseline_results: dict[str, dict],
) -> tuple[dict[str, Any], dict[str, dict]]:
    """Compare one configuration's action signatures with the baseline."""
    same = 0
    differences = []
    per_case: dict[str, dict] = {}
    for case_id in case_ids:
        current = results.get(case_id)
        baseline = baseline_results.get(case_id)
        if baseline is None:
            baseline_signature = {
                "decision": "error",
                "invalid_reasons": ["missing_result"],
            }
        else:
            baseline_signature = result_signature(baseline["analysis"])
        if current is None:
            current_signature = {
                "decision": "error",
                "invalid_reasons": ["missing_result"],
            }
        else:
            current_signature = result_signature(current["analysis"])
        identical = json.dumps(baseline_signature, sort_keys=True) == json.dumps(
            current_signature, sort_keys=True
        )
        entry = {
            "same": identical,
            "baseline": format_signature(baseline_signature),
            "current": format_signature(current_signature),
        }
        per_case[case_id] = entry
        if identical:
            same += 1
        else:
            differences.append({"case_id": case_id, **entry})
    summary = {
        "same": same,
        "different": len(differences),
        "different_cases": differences,
    }
    return summary, per_case
