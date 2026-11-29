"""Decide which pieces of gold evidence a retrieved chunk counts as.

Labels are character spans in the document, not chunk ids (E1). A chunk matches a
gold span when they overlap enough in either direction:

    overlap >= min_overlap * len(gold)    the chunk contains most of the answer, or
    overlap >= min_overlap * len(chunk)   the chunk is mostly answer (a small chunk
                                          inside a long gold passage).

Either direction alone fails for one chunk size: "chunk covers gold" punishes tiny
chunks cut from a long answer; "gold covers chunk" punishes large chunks that
contain a short answer.
"""

from __future__ import annotations

from collections.abc import Sequence

from retrievalbench.models import GoldSpan, RankedChunk


def overlap_length(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def chunk_matches_span(
    doc_id: str, start: int, end: int, gold: GoldSpan, min_overlap: float
) -> bool:
    if doc_id != gold.doc_id:
        return False
    inter = overlap_length(start, end, gold.start, gold.end)
    if inter == 0:
        return False
    return inter >= min_overlap * (gold.end - gold.start) or inter >= min_overlap * (end - start)


def match_ranking(
    ranked: Sequence[RankedChunk],
    gold_spans: Sequence[GoldSpan],
    k: int,
    min_overlap: float,
) -> list[frozenset[int]]:
    """For each of the top-k positions, the evidence ids that position matches.

    Matching any copy of a piece of evidence (E2) yields that evidence's id, so
    metrics downstream count evidence, not locations. The result may be shorter than
    k when the retriever returned fewer results (E7); it is never padded, so code
    downstream cannot index past the real list.
    """
    ordered = sorted(ranked, key=lambda r: r.rank)[:k]
    return [
        frozenset(
            gold.evidence
            for gold in gold_spans
            if chunk_matches_span(r.doc_id, r.start, r.end, gold, min_overlap)
        )
        for r in ordered
    ]
