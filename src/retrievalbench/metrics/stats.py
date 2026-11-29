"""Aggregation and uncertainty.

Every headline number is a macro-average over questions with a 95% percentile
bootstrap interval. Comparisons between two configurations use a paired bootstrap
on per-question differences, which removes the variance that comes from some
questions simply being harder than others.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from retrievalbench._types import FloatArray
from retrievalbench.metrics.evaluate import QuestionResult

METRICS = ("hit", "recall", "precision", "mrr", "ndcg")
DEFAULT_RESAMPLES = 10_000
SMALL_SAMPLE_THRESHOLD = 200


@dataclass(frozen=True)
class Estimate:
    mean: float
    low: float
    high: float
    n: int


@dataclass(frozen=True)
class Difference:
    """b minus a, paired by question."""

    mean: float
    low: float
    high: float
    n: int
    # Share of resamples where the difference was <= 0; a one-sided bootstrap
    # p-value. Reported next to the interval, never instead of it.
    share_not_better: float


# Above this many distinct (value) groups the multinomial draw is slower than
# resampling indices directly.
MAX_CATEGORIES = 64
INDEX_BATCH = 1_000


def _resampled_sums(arrays: Sequence[FloatArray], seed: int, resamples: int) -> list[FloatArray]:
    """Per-resample sums of each array, all arrays resampled with the same draws.

    Drawing n questions with replacement is the same as drawing multinomial counts
    over the questions, and questions with identical values can be pooled into one
    category whose probability is their share. Per-question metrics take few
    distinct values (Hit has two, MRR at most k + 1), so this samples exactly the
    same bootstrap distribution as resampling indices, in a fraction of the time
    and memory: resamples x categories instead of resamples x n.
    """
    stacked = np.vstack([np.asarray(a, dtype=float) for a in arrays])
    columns, counts = np.unique(stacked, axis=1, return_counts=True)
    n = stacked.shape[1]
    rng = np.random.default_rng(seed)
    if columns.shape[1] <= MAX_CATEGORIES:
        draws = rng.multinomial(n, counts / n, size=resamples).astype(float)
        return [draws @ columns[i] for i in range(len(arrays))]
    # Many distinct values (continuous scores): index resampling in batches, so a
    # 10,000 x n index matrix never sits in memory at once.
    parts: list[list[FloatArray]] = [[] for _ in arrays]
    for start in range(0, resamples, INDEX_BATCH):
        idx = rng.integers(0, n, size=(min(INDEX_BATCH, resamples - start), n))
        for out, row in zip(parts, stacked, strict=True):
            out.append(row[idx].sum(axis=1))
    return [np.concatenate(p) for p in parts]


def _interval(samples: FloatArray, level: float) -> tuple[float, float]:
    tail = (1.0 - level) / 2 * 100
    low, high = np.percentile(samples, [tail, 100 - tail])
    return float(low), float(high)


def bootstrap_mean(
    values: Sequence[float], seed: int, resamples: int = DEFAULT_RESAMPLES, level: float = 0.95
) -> Estimate:
    data = np.asarray(values, dtype=float)
    if data.size == 0:
        return Estimate(mean=0.0, low=0.0, high=0.0, n=0)
    (sums,) = _resampled_sums([data], seed, resamples)
    low, high = _interval(sums / data.size, level)
    return Estimate(mean=float(data.mean()), low=low, high=high, n=int(data.size))


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], seed: int, resamples: int = DEFAULT_RESAMPLES
) -> Difference:
    if len(a) != len(b):
        raise ValueError("paired comparison needs the same questions in both runs")
    diffs = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if diffs.size == 0:
        return Difference(0.0, 0.0, 0.0, 0, 1.0)
    (sums,) = _resampled_sums([diffs], seed, resamples)
    means = sums / diffs.size
    low, high = _interval(means, 0.95)
    share = float((means <= 0).mean())
    return Difference(float(diffs.mean()), low, high, int(diffs.size), share)


def sample_size_warning(n: int, threshold: int = SMALL_SAMPLE_THRESHOLD) -> str | None:
    """E6: below a few hundred questions, differences of a few points are mostly noise."""
    if n >= threshold:
        return None
    return (
        f"Only {n} questions (fewer than {threshold}). Confidence intervals are wide; "
        "treat small differences between configurations as noise."
    )


def metric_values(results: Sequence[QuestionResult], metric: str) -> list[float]:
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {METRICS}")
    return [float(getattr(r.scores, metric)) for r in results]


def bootstrap_ratio(
    numerators: Sequence[float],
    denominators: Sequence[float],
    seed: int,
    resamples: int = DEFAULT_RESAMPLES,
    level: float = 0.95,
) -> Estimate:
    """Interval for sum(numerators) / sum(denominators), resampling questions."""
    num = np.asarray(numerators, dtype=float)
    den = np.asarray(denominators, dtype=float)
    if num.size == 0 or den.sum() == 0:
        return Estimate(mean=0.0, low=0.0, high=0.0, n=int(num.size))
    num_sums, den_sums = _resampled_sums([num, den], seed, resamples)
    # A resample can only have a zero denominator if every denominator drawn is 0;
    # such a resample carries no information and is scored as 0.
    ratios = np.divide(num_sums, den_sums, out=np.zeros(resamples), where=den_sums > 0)
    low, high = _interval(ratios, level)
    pooled = float(num.sum()) / float(den.sum())
    return Estimate(pooled, low, high, int(num.size))


def micro_estimate(
    results: Sequence[QuestionResult], metric: str, seed: int, resamples: int = DEFAULT_RESAMPLES
) -> Estimate:
    """E10: pooled over all evidence (recall) or all retrieved slots (precision).

    Micro and macro only differ for recall and precision. Hit, MRR and nDCG are
    per-question quantities, so their micro-average is their macro-average.
    """
    if metric == "recall":
        return bootstrap_ratio(
            [r.scores.evidence_covered for r in results],
            [r.scores.evidence_total for r in results],
            seed,
            resamples,
        )
    if metric == "precision":
        return bootstrap_ratio(
            [r.scores.credited_positions for r in results], [r.k for r in results], seed, resamples
        )
    return bootstrap_mean(metric_values(results, metric), seed, resamples)


def median_first_hit_rank(results: Sequence[QuestionResult]) -> float | None:
    """Median over all questions, counting a miss as worse than any rank.

    Returns None when at least half the questions have no hit in the top k, since
    the median is then "beyond k" and no number would be honest.
    """
    if not results:
        return None
    ranks = sorted(
        r.scores.first_hit_rank if r.scores.first_hit_rank is not None else float("inf")
        for r in results
    )
    median = statistics.median(ranks)
    return None if median == float("inf") else float(median)


@dataclass(frozen=True)
class Summary:
    n: int
    averaging: Literal["macro", "micro"]
    metrics: dict[str, Estimate]
    by_question_type: dict[str, dict[str, Estimate]]
    by_document: dict[str, dict[str, Estimate]]
    median_first_hit_rank: float | None
    warnings: tuple[str, ...]


def _estimates(
    results: Sequence[QuestionResult],
    seed: int,
    resamples: int,
    averaging: Literal["macro", "micro"] = "macro",
) -> dict[str, Estimate]:
    if averaging == "micro":
        return {m: micro_estimate(results, m, seed, resamples) for m in METRICS}
    return {m: bootstrap_mean(metric_values(results, m), seed, resamples) for m in METRICS}


def summarize(
    results: Sequence[QuestionResult],
    seed: int,
    resamples: int = DEFAULT_RESAMPLES,
    averaging: Literal["macro", "micro"] = "macro",
) -> Summary:
    """Overall estimates plus the mandatory breakdowns (E11).

    The breakdowns are always computed: a high average can hide a question type the
    configuration fails on completely.
    """
    metrics = _estimates(results, seed, resamples, averaging)

    by_type: dict[str, list[QuestionResult]] = defaultdict(list)
    by_doc: dict[str, list[QuestionResult]] = defaultdict(list)
    for r in results:
        by_type[r.question_type].append(r)
        for doc_id in r.doc_ids:
            by_doc[doc_id].append(r)

    warnings = [w for w in [sample_size_warning(len(results))] if w]
    return Summary(
        n=len(results),
        averaging=averaging,
        metrics=metrics,
        by_question_type={
            t: _estimates(rs, seed, resamples, averaging) for t, rs in sorted(by_type.items())
        },
        by_document={
            d: _estimates(rs, seed, resamples, averaging) for d, rs in sorted(by_doc.items())
        },
        median_first_hit_rank=median_first_hit_rank(results),
        warnings=tuple(warnings),
    )
