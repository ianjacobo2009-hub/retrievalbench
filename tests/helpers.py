from __future__ import annotations

from pathlib import Path

from retrievalbench.models import Document, GoldSpan, RankedChunk

FIXTURES = Path(__file__).parent / "fixtures"

# Fixture project used by the integration and UI tests: 5 documents, 20 questions,
# 3 chunkers x 3 retrievers, hash embeddings so nothing is downloaded.
CONFIG = """\
corpus: corpus
evalset: work/evalset.jsonl
workdir: work
seed: 13
split: all
top_k: [1, 3, 5]
bootstrap_resamples: 500
chunkers:
  - {kind: fixed_tokens, size: 48, overlap: 8}
  - {kind: sentence, max_tokens: 64}
  - {kind: markdown, size: 96}
retrievers:
  - {kind: bm25}
  - {kind: dense, embedder: fake-hash}
  - {kind: hybrid, embedder: fake-hash}
"""


def make_doc(text: str, path: str = "doc.txt") -> Document:
    return Document.from_canonical_text(text, source_path=path)


def ranked(doc_id: str, spans: list[tuple[int, int]]) -> list[RankedChunk]:
    """Ranked list in the given order; chunk ids derived from offsets for readability."""
    return [
        RankedChunk(rank=i, chunk_id=f"c{s}-{e}", doc_id=doc_id, start=s, end=e, score=1.0 / i)
        for i, (s, e) in enumerate(spans, start=1)
    ]


def gold(doc_id: str, start: int, end: int, evidence: int = 0) -> GoldSpan:
    return GoldSpan(doc_id=doc_id, start=start, end=end, evidence=evidence)
