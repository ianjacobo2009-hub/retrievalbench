"""BM25 (Okapi) baseline. Lexical retrieval is the comparison point every dense
configuration has to beat to be worth its cost."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from rank_bm25 import BM25Okapi

from retrievalbench._types import FloatArray
from retrievalbench.models import Chunk, RankedChunk
from retrievalbench.retrieval.analyzer import Analyzer
from retrievalbench.retrieval.base import rank_by_score


class BM25Retriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        analyzer: Analyzer,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._chunks = list(chunks)
        self._analyzer = analyzer
        corpus = [analyzer(c.text) for c in self._chunks]
        # rank_bm25 divides by the average document length; an all-empty corpus
        # would raise, so it gets a placeholder token that no query can produce.
        self._bm25 = BM25Okapi([doc or ["\x00"] for doc in corpus], k1=k1, b=b) if corpus else None

    @property
    def index_bytes(self) -> int:
        # Rough size of the postings: one (term, frequency) entry per distinct term per chunk.
        if self._bm25 is None:
            return 0
        return int(sum(len(freqs) for freqs in self._bm25.doc_freqs) * 16)

    def scores(self, query: str) -> FloatArray:
        if self._bm25 is None:
            return np.zeros(0)
        return np.asarray(self._bm25.get_scores(self._analyzer(query)), dtype=np.float64)

    def search(self, queries: list[str], k: int) -> list[list[RankedChunk]]:
        return [rank_by_score(self._chunks, self.scores(q), k) for q in queries]
