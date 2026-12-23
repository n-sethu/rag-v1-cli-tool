"""Retrieval metrics with company-clustered bootstrap confidence intervals."""

import random
from collections import defaultdict
from collections.abc import Callable, Sequence


def first_hit_rank(hits: Sequence[bool]) -> int | None:
    """1-based rank of the first relevant result, or None."""
    return next((i + 1 for i, h in enumerate(hits) if h), None)


def recall_at_k(hits: Sequence[bool], k: int) -> float:
    """1 if any of the top k results is relevant (an evidence page), else 0."""
    return float(any(hits[:k]))


def reciprocal_rank(hits: Sequence[bool]) -> float:
    rank = first_hit_rank(hits)
    return 1.0 / rank if rank else 0.0


def cluster_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[str],
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
    stat: Callable[[list[float]], float] = lambda v: sum(v) / len(v),
) -> tuple[float, float]:
    """Percentile CI that resamples whole clusters (companies), since questions about
    the same company are not independent."""
    by_cluster: dict[str, list[float]] = defaultdict(list)
    for v, c in zip(values, clusters, strict=True):
        by_cluster[c].append(v)
    groups = list(by_cluster.values())
    rng = random.Random(seed)
    stats = []
    for _ in range(n_resamples):
        sample = [v for g in rng.choices(groups, k=len(groups)) for v in g]
        stats.append(stat(sample))
    stats.sort()
    lo = stats[int(alpha / 2 * n_resamples)]
    hi = stats[int((1 - alpha / 2) * n_resamples) - 1]
    return lo, hi


def paired_diff_ci(
    a: Sequence[float],
    b: Sequence[float],
    clusters: Sequence[str],
    n_resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean of (b - a) per question, with a company-clustered bootstrap 95% CI."""
    diffs = [y - x for x, y in zip(a, b, strict=True)]
    lo, hi = cluster_bootstrap_ci(diffs, clusters, n_resamples=n_resamples, seed=seed)
    return sum(diffs) / len(diffs), lo, hi
