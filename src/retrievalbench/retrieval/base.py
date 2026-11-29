"""Shared ranking helpers.

Every retriever returns its results through `rank_by_score`, which breaks score
ties by chunk id. Without that, two chunks with identical scores (duplicates, or
BM25 on short chunks) can swap places between runs and change MRR (R2).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np

from retrievalbench._types import FloatArray
from retrievalbench.models import Chunk, RankedChunk


class Retriever(Protocol):
    def search(self, queries: list[str], k: int) -> list[list[RankedChunk]]: ...


def rank_by_score(chunks: Sequence[Chunk], scores: FloatArray, k: int) -> list[RankedChunk]:
    """Top k chunks by descending score, ties broken by ascending chunk id."""
    k = min(k, len(chunks))
    if k <= 0:
        return []
    # argpartition keeps this O(n) per query; the boundary is widened to include
    # every chunk tied with the k-th score so the tie-break sees all candidates.
    if k < len(chunks):
        kth = np.partition(-scores, k - 1)[k - 1]
        candidates = np.flatnonzero(-scores <= kth)
    else:
        candidates = np.arange(len(chunks))
    order = sorted(candidates.tolist(), key=lambda i: (-float(scores[i]), chunks[i].chunk_id))
    return [
        RankedChunk(
            rank=rank,
            chunk_id=chunks[i].chunk_id,
            doc_id=chunks[i].doc_id,
            start=chunks[i].start,
            end=chunks[i].end,
            score=float(scores[i]),
        )
        for rank, i in enumerate(order[:k], start=1)
    ]
