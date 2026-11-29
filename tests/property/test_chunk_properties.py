"""Invariants that must hold for any text, checked with generated inputs."""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from retrievalbench.chunking import chunk_document
from retrievalbench.chunking.tokens import default_counter
from retrievalbench.config import (
    FixedTokensConfig,
    MarkdownConfig,
    RecursiveConfig,
    SentenceConfig,
)
from retrievalbench.ingest import canonicalize
from tests.helpers import make_doc

# Words from both languages plus emoji, accents and punctuation, so token boundaries
# land inside multi-byte characters as often as possible (C7).
_WORDS = st.sampled_from(
    [
        "the",
        "retrieval",
        "café",
        "niño",
        "acción",
        "🚀",
        "e\u0301",
        "data.",
        "¿Qué?",
        "¡Sí!",
        "Dr.",
        "x",
        "1.5",
        "#",
        "|",
        "-",
        "```",
        "\n",
        "\n\n",
        "  ",
        "\t",
    ]
)
TEXTS = st.lists(_WORDS, min_size=1, max_size=120).map(lambda ws: canonicalize(" ".join(ws)))

CONFIGS = st.one_of(
    st.builds(
        lambda size, frac: FixedTokensConfig(size=size, overlap=int((size - 1) // 2 * frac)),
        st.integers(2, 40),
        st.floats(0, 1),
    ),
    st.builds(SentenceConfig, max_tokens=st.integers(2, 40), overlap_sentences=st.integers(0, 2)),
    st.builds(RecursiveConfig, size=st.integers(2, 40)),
    st.builds(MarkdownConfig, size=st.integers(2, 40)),
)

PROPERTY_SETTINGS = settings(
    max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)


@PROPERTY_SETTINGS
@given(text=TEXTS, config=CONFIGS)
def test_C4_chunk_text_equals_document_slice(text: str, config: object) -> None:
    doc = make_doc(text)
    for chunk in chunk_document(doc, config, default_counter()).chunks:  # type: ignore[arg-type]
        assert doc.text[chunk.start : chunk.end] == chunk.text
        assert chunk.text.strip(), "C3: no empty chunks"
        assert chunk.text == chunk.text.strip()


@PROPERTY_SETTINGS
@given(text=TEXTS, size=st.integers(1, 30))
def test_C2_zero_overlap_chunks_cover_all_non_whitespace(text: str, size: int) -> None:
    doc = make_doc(text)
    chunks = chunk_document(doc, FixedTokensConfig(size=size), default_counter()).chunks
    covered = [False] * len(text)
    for c in chunks:
        for i in range(c.start, c.end):
            covered[i] = True
    missing = [i for i, ch in enumerate(text) if not ch.isspace() and not covered[i]]
    assert not missing


@PROPERTY_SETTINGS
@given(text=TEXTS, config=CONFIGS)
def test_chunks_are_sorted_and_unique(text: str, config: object) -> None:
    chunks = chunk_document(make_doc(text), config, default_counter()).chunks  # type: ignore[arg-type]
    spans = [(c.start, c.end) for c in chunks]
    assert spans == sorted(set(spans))
