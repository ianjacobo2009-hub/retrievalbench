"""Exact dense retrieval with faiss.IndexFlatIP.

Exact search is the default because an approximate index loses some true nearest
neighbours, and the report would then blame the embedding model for an indexing
shortcut (R1). Vectors are L2-normalized, so inner product equals cosine (M2).
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import faiss
import numpy as np

from retrievalbench._types import FloatArray
from retrievalbench.embedding.cache import Embedder
from retrievalbench.models import Chunk, RankedChunk
from retrievalbench.retrieval.base import rank_by_score

# Unit-norm check tolerance; float32 sums of 384+ squares drift by ~1e-6.
NORM_TOLERANCE = 1e-3

# torch and faiss each bundle their own OpenMP runtime. When both start thread
# pools in one process (seen on Intel macOS), faiss's search segfaults or hangs.
# Exact search over tens of thousands of vectors is fast on one thread, so faiss
# stays single-threaded and torch keeps its threads for encoding.
faiss.omp_set_num_threads(1)


class NotNormalizedError(ValueError):
    pass


def assert_unit_norm(vectors: FloatArray) -> None:
    if vectors.size == 0:
        return
    norms = np.linalg.norm(vectors, axis=1)
    bad = np.abs(norms[norms > 0] - 1.0) > NORM_TOLERANCE
    if bad.any():
        raise NotNormalizedError(
            f"{int(bad.sum())} vectors are not unit length, so inner product would not be "
            "cosine similarity; set normalize=True for this model in the registry"
        )


class DenseRetriever:
    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder) -> None:
        self._chunks = list(chunks)
        self._embedder = embedder
        started = time.perf_counter()
        vectors = embedder.embed_passages([c.text for c in self._chunks])
        # Kept apart from index build time: embedding dominates and is cached
        # between runs, so mixing them would make cached pipelines look faster.
        self.embed_seconds = time.perf_counter() - started
        assert_unit_norm(vectors)
        self.index = faiss.IndexFlatIP(embedder.spec.dim)
        if len(vectors):
            self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    @property
    def index_bytes(self) -> int:
        return int(self.index.ntotal * self.index.d * 4)

    def search(self, queries: list[str], k: int) -> list[list[RankedChunk]]:
        if not self._chunks:
            return [[] for _ in queries]
        q = self._embedder.embed_queries(queries)
        assert_unit_norm(q)
        # Fetch a margin beyond k so ties at the cutoff can be broken by chunk id
        # rather than by faiss's internal order.
        fetch = min(len(self._chunks), k * 2 + 10)
        scores, ids = self.index.search(np.ascontiguousarray(q, dtype=np.float32), fetch)
        results = []
        for row_scores, row_ids in zip(scores, ids, strict=True):
            keep = row_ids >= 0
            subset = [self._chunks[i] for i in row_ids[keep]]
            results.append(rank_by_score(subset, row_scores[keep], k))
        return results
