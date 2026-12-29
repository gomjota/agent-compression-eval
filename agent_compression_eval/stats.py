"""Statistical helpers used by the study analysis.

Only the Python standard library is required. All randomized procedures use
a fixed default RNG seed so tables are reproducible.
"""

from __future__ import annotations

import math
import random
from collections import Counter

DEFAULT_RNG_SEED = 20261228
DEFAULT_RESAMPLES = 10000


def mean(values: list[float]) -> float:
    """Return the arithmetic mean, or NaN for an empty list."""
    return sum(values) / len(values) if values else float("nan")


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    """Return the Wilson score interval for a binomial proportion."""
    if total == 0:
        return [float("nan"), float("nan")]
    phat = successes / total
    denom = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    half = (
        z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denom
    )
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def bootstrap_mean_ci(
    values: list[float],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_RNG_SEED,
) -> list[float]:
    """Return a percentile bootstrap 95% CI for the mean of values."""
    rng = random.Random(seed)
    n = len(values)
    if n == 0:
        return [float("nan"), float("nan")]
    estimates = []
    for _ in range(resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        estimates.append(sum(sample) / n)
    estimates.sort()
    lo = estimates[int(0.025 * resamples)]
    hi = estimates[int(0.975 * resamples) - 1]
    return [round(lo, 4), round(hi, 4)]


def paired_permutation_p(
    differences: list[float],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_RNG_SEED,
) -> float:
    """Two-sided sign-flip permutation p-value for paired differences."""
    if not differences:
        return float("nan")
    observed = abs(mean(differences))
    rng = random.Random(seed)
    count = 0
    for _ in range(resamples):
        permuted = [value if rng.random() < 0.5 else -value for value in differences]
        if abs(sum(permuted) / len(permuted)) >= observed - 1e-12:
            count += 1
    return round((count + 1) / (resamples + 1), 5)


def exact_mcnemar_p(improved: int, worsened: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts."""
    discordant = improved + worsened
    if discordant == 0:
        return 1.0
    cutoff = min(improved, worsened)
    tail = sum(math.comb(discordant, k) for k in range(cutoff + 1)) / (2**discordant)
    return round(min(1.0, 2 * tail), 5)


def holm_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvalues.items(), key=lambda item: item[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for index, (key, pvalue) in enumerate(items):
        value = min(1.0, (m - index) * pvalue)
        running = max(running, value)
        adjusted[key] = round(running, 5)
    return adjusted


def js_divergence(p_counts: Counter, q_counts: Counter) -> float:
    """Base-2 Jensen-Shannon divergence between two empirical distributions."""
    keys = set(p_counts) | set(q_counts)
    p_total = sum(p_counts.values())
    q_total = sum(q_counts.values())
    if p_total == 0 or q_total == 0:
        return float("nan")
    divergence = 0.0
    for key in keys:
        p = p_counts.get(key, 0) / p_total
        q = q_counts.get(key, 0) / q_total
        middle = 0.5 * (p + q)
        if p > 0:
            divergence += 0.5 * p * math.log2(p / middle)
        if q > 0:
            divergence += 0.5 * q * math.log2(q / middle)
    return divergence


def paired_binary_analysis(
    case_ids: list[str],
    baseline: dict[str, bool],
    current: dict[str, bool],
) -> dict:
    """Compare paired binary outcomes for a configuration vs baseline."""
    base = [int(baseline[cid]) for cid in case_ids]
    cur = [int(current[cid]) for cid in case_ids]
    differences = [cur_value - base_value for base_value, cur_value in zip(base, cur)]
    improved = sum(
        1 for base_value, cur_value in zip(base, cur) if not base_value and cur_value
    )
    worsened = sum(
        1 for base_value, cur_value in zip(base, cur) if base_value and not cur_value
    )
    return {
        "baseline_successes": sum(base),
        "current_successes": sum(cur),
        "n": len(case_ids),
        "difference": round(mean(differences), 4),
        "difference_ci95": bootstrap_mean_ci([float(x) for x in differences]),
        "permutation_p": paired_permutation_p([float(x) for x in differences]),
        "improved_cases": improved,
        "worsened_cases": worsened,
        "mcnemar_exact_p": exact_mcnemar_p(improved, worsened),
    }
