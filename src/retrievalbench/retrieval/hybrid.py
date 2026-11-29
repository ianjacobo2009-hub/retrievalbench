"""Hybrid retrieval with Reciprocal Rank Fusion.

BM25 scores are unbounded and corpus-dependent while cosine sits in [-1, 1], so
adding or weighting raw scores lets one side dominate depending on the corpus (R3).
RRF uses only ranks: score(chunk) = sum over retrievers of 1 / (RRF_K + rank).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from retrievalbench.models import RankedChunk
from retrievalbench.retrieval.base import Retriever

# k=60 from Cormack, Clarke and Buettcher (2009); it damps the influence of the
# very top ranks so one retriever's confident first result cannot decide alone.
RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RankedChunk]], k: int, rrf_k: int = RRF_K
) -> list[RankedChunk]:
    fused: dict[str, float] = defaultdict(float)
    first_seen: dict[str, RankedChunk] = {}
    for ranking in rankings:
        for item in ranking:
            fused[item.chunk_id] += 1.0 / (rrf_k + item.rank)
            first_seen.setdefault(item.chunk_id, item)
    order = sorted(fused, key=lambda cid: (-fused[cid], cid))[:k]
    return [
        first_seen[cid].model_copy(update={"rank": rank, "score": fused[cid]})
        for rank, cid in enumerate(order, start=1)
    ]


class HybridRetriever:
    def __init__(self, retrievers: Sequence[Retriever], depth: int = 100) -> None:
        self._retrievers = list(retrievers)
        # Each side contributes its top `depth`; a chunk outside every list scores 0.
        self._depth = depth

    def search(self, queries: list[str], k: int) -> list[list[RankedChunk]]:
        per_retriever = [r.search(queries, max(k, self._depth)) for r in self._retrievers]
        return [
            reciprocal_rank_fusion([lists[i] for lists in per_retriever], k)
            for i in range(len(queries))
        ]
