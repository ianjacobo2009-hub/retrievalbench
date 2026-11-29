from __future__ import annotations

import numpy as np
import pytest

from retrievalbench.embedding import Embedder, get_spec
from retrievalbench.models import Chunk, RankedChunk
from retrievalbench.retrieval import (
    Analyzer,
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    NotNormalizedError,
    Reranker,
    assert_unit_norm,
    rank_by_score,
    reciprocal_rank_fusion,
)
from retrievalbench.retrieval.base import Retriever


def _chunk(i: int, text: str, doc: str = "d") -> Chunk:
    return Chunk(
        chunk_id=f"c{i:03d}",
        doc_id=doc,
        start=i * 1000,
        end=i * 1000 + len(text),
        text=text,
        token_count=len(text.split()),
    )


TEXTS = [
    "the moon pulls the oceans and causes tides",
    "coffee grows in the bean belt between the tropics",
    "suspension bridges hang the deck from cables",
    "spring tides happen at new moon and full moon",
    "a lexer turns characters into tokens",
]
CHUNKS = [_chunk(i, t) for i, t in enumerate(TEXTS)]


def _fake_embedder() -> Embedder:
    from retrievalbench.embedding import HashEncoder

    spec = get_spec("fake-hash")
    return Embedder(spec, HashEncoder(spec.dim))


def test_R1_dense_search_is_exact() -> None:
    emb = _fake_embedder()
    retriever = DenseRetriever(CHUNKS, emb)
    query = "why are there tides with the moon"
    got = [r.chunk_id for r in retriever.search([query], k=5)[0]]
    passages = emb.embed_passages([c.text for c in CHUNKS])
    q = emb.embed_queries([query])[0]
    scores = passages @ q
    expected = [
        c.chunk_id for c in sorted(CHUNKS, key=lambda c: (-scores[CHUNKS.index(c)], c.chunk_id))
    ]
    assert got == expected


def test_R2_ties_are_broken_by_chunk_id() -> None:
    chunks = [_chunk(i, "same") for i in (4, 2, 9, 1)]
    ranked = rank_by_score(chunks, np.array([1.0, 1.0, 1.0, 0.5]), k=2)
    assert [r.chunk_id for r in ranked] == ["c002", "c004"]


def test_R2_tie_at_the_cutoff_is_resolved_the_same_way() -> None:
    chunks = [_chunk(i, "x") for i in range(10)]
    scores = np.array([0.9] + [0.5] * 9)
    first = [r.chunk_id for r in rank_by_score(chunks[::-1], scores[::-1], k=3)]
    second = [r.chunk_id for r in rank_by_score(chunks, scores, k=3)]
    assert first == second == ["c000", "c001", "c002"]


def test_R2_repeated_dense_searches_are_identical() -> None:
    retriever = DenseRetriever([*CHUNKS, _chunk(7, TEXTS[0])], _fake_embedder())
    a = retriever.search(["moon tides"], k=4)
    b = retriever.search(["moon tides"], k=4)
    assert a == b


def test_rank_by_score_short_lists() -> None:
    assert rank_by_score([], np.array([]), k=5) == []
    assert len(rank_by_score(CHUNKS[:2], np.array([0.1, 0.2]), k=5)) == 2


def test_M2_unnormalized_vectors_are_rejected() -> None:
    with pytest.raises(NotNormalizedError, match="normalize=True"):
        assert_unit_norm(np.array([[3.0, 4.0]]))
    assert_unit_norm(np.array([[0.6, 0.8], [0.0, 0.0]]))


def test_R3_rrf_ignores_score_scales() -> None:
    def ranked(ids: list[str], scores: list[float]) -> list[RankedChunk]:
        return [
            RankedChunk(rank=i + 1, chunk_id=c, doc_id="d", start=0, end=1, score=s)
            for i, (c, s) in enumerate(zip(ids, scores, strict=True))
        ]

    # BM25 scores in the hundreds, cosine near 0.3: raw addition would let BM25 win alone.
    bm25 = ranked(["a", "b", "c"], [900.0, 850.0, 10.0])
    dense = ranked(["c", "b", "a"], [0.31, 0.30, 0.01])
    fused = reciprocal_rank_fusion([bm25, dense], k=3)
    # a and c: 1/61 + 1/63 = 0.032266 each (tied, so by id); b: 2/62 = 0.032258.
    # Raw score addition would instead give a: 900.01, b: 850.30, c: 10.31.
    assert [r.chunk_id for r in fused] == ["a", "c", "b"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 63)
    scaled = reciprocal_rank_fusion([ranked(["a", "b", "c"], [9e9, 1e9, 1.0]), dense], k=3)
    assert [r.chunk_id for r in scaled] == [r.chunk_id for r in fused]


def test_hybrid_combines_both_retrievers() -> None:
    bm25 = BM25Retriever(CHUNKS, Analyzer("en"))
    dense = DenseRetriever(CHUNKS, _fake_embedder())
    hybrid = HybridRetriever([bm25, dense], depth=5)
    top = hybrid.search(["lexer tokens"], k=2)[0]
    assert top[0].chunk_id == "c004"
    assert [r.rank for r in top] == [1, 2]


def test_R4_spanish_analyzer_folds_accents_and_drops_stopwords() -> None:
    a = Analyzer("es")
    assert a("La Fotosíntesis ocurre en los cloroplastos") == [
        "fotosintesis",
        "ocurre",
        "cloroplastos",
    ]
    assert Analyzer("es", fold=False)("Canción") == ["canción"]
    assert Analyzer("en", remove_stopwords=False)("The Moon") == ["the", "moon"]


def test_R4_bm25_matches_across_accent_differences() -> None:
    chunks = [_chunk(0, "La fotosíntesis ocurre en los cloroplastos"), _chunk(1, "El café crece")]
    top = BM25Retriever(chunks, Analyzer("es")).search(["fotosintesis"], k=1)[0]
    assert top[0].chunk_id == "c000"


def test_bm25_handles_empty_corpus_and_empty_chunks() -> None:
    assert BM25Retriever([], Analyzer()).search(["x"], k=3) == [[]]
    # BM25's idf is log((N - n + 0.5) / (n + 0.5)); it needs N >= 3 for a term in one
    # chunk to get positive weight, so the corpus has four chunks.
    texts = ["the and of", "moon", "sun", "stars"]
    only_stopwords = BM25Retriever([_chunk(i, t) for i, t in enumerate(texts)], Analyzer())
    assert only_stopwords.search(["moon"], k=1)[0][0].chunk_id == "c001"
    assert only_stopwords.index_bytes > 0


class _Fixed:
    def __init__(self, ids: list[str]) -> None:
        self.ids = ids

    def search(self, queries: list[str], k: int) -> list[list[RankedChunk]]:
        by_id = {c.chunk_id: c for c in CHUNKS}
        return [
            [
                RankedChunk(
                    rank=i + 1,
                    chunk_id=c,
                    doc_id="d",
                    start=by_id[c].start,
                    end=by_id[c].end,
                    score=1.0,
                )
                for i, c in enumerate(self.ids[:k])
            ]
            for _ in queries
        ]


def test_R5_reranker_counts_truncated_pairs_and_reorders() -> None:
    first: Retriever = _Fixed(["c000", "c001", "c003"])

    def score(query: str, texts: list[str]) -> list[float]:
        return [float(sum(w in t for w in query.split())) for t in texts]

    def count(text: str) -> int:
        return len(text.split())

    reranker = Reranker(first, CHUNKS, score, count, max_tokens=10, candidates=3)
    top = reranker.search(["spring tides moon"], k=2)[0]
    assert [r.chunk_id for r in top] == ["c003", "c000"]
    # Budget is 10 - 3 query tokens = 7; texts of 8, 9 and 9 words all exceed it.
    assert reranker.stats.truncated == 3
    assert reranker.stats.pairs == 3
