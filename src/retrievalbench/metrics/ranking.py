"""Per-question ranking metrics over span matches.

Input is `matches`: for each retrieved position (rank 1, 2, ...), the set of
evidence ids that position matches, already cut to the top k. "Evidence" is a
gold span or a group of interchangeable copies of one (see GoldSpan.evidence).
Formulas and worked examples are in docs/methodology.md.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

Matches = Sequence[frozenset[int]]


@dataclass(frozen=True)
class QuestionScores:
    hit: float
    recall: float
    precision: float
    mrr: float
    ndcg: float
    first_hit_rank: int | None
    # Raw counts so micro-averages can be computed without re-scoring (E10).
    evidence_covered: int
    evidence_total: int
    credited_positions: int


def first_cover_ranks(matches: Matches) -> dict[int, int]:
    """1-based rank at which each piece of evidence is first matched."""
    ranks: dict[int, int] = {}
    for rank, covered in enumerate(matches, start=1):
        for evidence in covered:
            ranks.setdefault(evidence, rank)
    return ranks


def credited_positions(matches: Matches) -> int:
    """Positions that match at least one piece of evidence not matched higher up.

    Three overlapping chunks that all contain the same answer earn credit once (E9);
    otherwise a chunker with heavy overlap would look more precise just by
    returning the same evidence repeatedly.
    """
    seen: set[int] = set()
    credited = 0
    for covered in matches:
        if covered - seen:
            credited += 1
        seen |= covered
    return credited


def score_question(matches: Matches, n_evidence: int, k: int) -> QuestionScores:
    if k < 1:
        raise ValueError("k must be at least 1")
    if n_evidence < 1:
        raise ValueError("a question needs at least one piece of evidence")
    matches = list(matches)[:k]
    firsts = first_cover_ranks(matches)
    first_hit = min(firsts.values(), default=None)
    credited = credited_positions(matches)
    return QuestionScores(
        hit=1.0 if first_hit is not None else 0.0,
        recall=len(firsts) / n_evidence,
        # Divided by k, not by the list length: a retriever that returns only two
        # results for k=5 used fewer slots, but the reader still asked for five (E7).
        precision=credited / k,
        mrr=1.0 / first_hit if first_hit is not None else 0.0,
        ndcg=ndcg(firsts, n_evidence, k),
        first_hit_rank=first_hit,
        evidence_covered=len(firsts),
        evidence_total=n_evidence,
        credited_positions=credited,
    )


def _discount(rank: int) -> float:
    return 1.0 / math.log2(rank + 1)


def ndcg(first_ranks: dict[int, int], n_evidence: int, k: int) -> float:
    """Binary-relevance nDCG where the relevant items are pieces of evidence.

    Each piece contributes gain 1 at the rank where it is first covered. The ideal
    places them at ranks 1..min(n_evidence, k). One chunk can cover several pieces
    at once, which can beat that ideal, so the score is capped at 1. With no
    relevant item the ideal DCG would be 0; the score is defined as 0 instead of
    dividing (E8).
    """
    ideal = sum(_discount(r) for r in range(1, min(n_evidence, k) + 1))
    if ideal == 0.0:
        return 0.0
    dcg = sum(_discount(r) for r in first_ranks.values())
    return min(1.0, dcg / ideal)
