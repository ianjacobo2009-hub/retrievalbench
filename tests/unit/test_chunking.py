from __future__ import annotations

import pytest
from pydantic import ValidationError

from retrievalbench.chunking import (
    ChunkTooLongError,
    check_max_length,
    chunk_corpus,
    chunk_document,
)
from retrievalbench.chunking.markdown import markdown_sections
from retrievalbench.chunking.tokens import TiktokenCounter
from retrievalbench.config import (
    FixedTokensConfig,
    MarkdownConfig,
    RecursiveConfig,
    SentenceConfig,
)
from retrievalbench.metrics.matching import match_ranking
from retrievalbench.metrics.ranking import score_question
from retrievalbench.models import Chunk, Document, RankedChunk
from retrievalbench.textspans import sentence_spans
from tests.helpers import gold, make_doc

PROSE = (
    "Retrieval quality is measured per question. Dr. Smith wrote the first draft in 2019. "
    "It covered BM25 and dense retrieval!\n\n"
    "The second paragraph is about chunking. Small chunks are precise. Large chunks carry "
    "more context, but they dilute the embedding.\n\n"
    "¿Funciona en español? Sí, también funciona con acentos y con emoji 🚀 en el texto."
)


def _assert_offsets(doc: Document, chunks: list[Chunk]) -> None:
    for c in chunks:
        assert doc.text[c.start : c.end] == c.text


@pytest.mark.parametrize(
    "config",
    [
        FixedTokensConfig(size=16, overlap=4),
        SentenceConfig(max_tokens=24),
        SentenceConfig(max_tokens=24, overlap_sentences=1),
        RecursiveConfig(size=20),
        MarkdownConfig(size=20),
    ],
    ids=lambda c: c.kind,
)
def test_C4_every_chunk_matches_canonical_text(config, counter: TiktokenCounter) -> None:  # type: ignore[no-untyped-def]
    doc = make_doc(PROSE)
    result = chunk_document(doc, config, counter)
    assert result.chunks
    _assert_offsets(doc, result.chunks)


def test_C1_sentence_chunker_never_cuts_inside_a_sentence(counter: TiktokenCounter) -> None:
    doc = make_doc(PROSE)
    sentences = sentence_spans(doc.text)
    boundaries = {s for s, _ in sentences} | {e for _, e in sentences}
    for c in chunk_document(doc, SentenceConfig(max_tokens=30), counter).chunks:
        assert c.start in boundaries
        assert c.end in boundaries


def test_C1_fixed_token_chunks_start_and_end_on_word_edges(counter: TiktokenCounter) -> None:
    doc = make_doc(PROSE)
    for c in chunk_document(doc, FixedTokensConfig(size=12), counter).chunks:
        assert not c.text[0].isspace()
        assert not c.text[-1].isspace()


def test_sentence_splitter_respects_abbreviations() -> None:
    text = "Dr. Smith arrived. He left at 5 p.m. on Monday. J. R. R. Tolkien wrote it."
    pieces = [text[s:e] for s, e in sentence_spans(text)]
    assert pieces[0] == "Dr. Smith arrived."


def test_oversized_sentence_is_split_not_dropped(counter: TiktokenCounter) -> None:
    doc = make_doc(" ".join(["word"] * 200) + ".")
    chunks = chunk_document(doc, SentenceConfig(max_tokens=50), counter).chunks
    assert len(chunks) >= 4
    assert all(c.token_count <= 51 for c in chunks)
    _assert_offsets(doc, chunks)


def test_C2_overlap_must_be_below_half_of_size() -> None:
    with pytest.raises(ValidationError, match="less than half"):
        FixedTokensConfig(size=100, overlap=50)
    with pytest.raises(ValidationError, match="less than half"):
        FixedTokensConfig(size=10, overlap=40)
    FixedTokensConfig(size=100, overlap=49)


def test_C2_overlap_window_always_advances(counter: TiktokenCounter) -> None:
    doc = make_doc("one two three four five six seven eight nine ten " * 20)
    chunks = chunk_document(doc, FixedTokensConfig(size=8, overlap=3), counter).chunks
    starts = [c.start for c in chunks]
    assert starts == sorted(set(starts))


def test_C3_whitespace_only_windows_are_dropped_and_counted(counter: TiktokenCounter) -> None:
    doc = make_doc("Real text here." + " \n" * 300 + "More text.")
    result = chunk_document(doc, FixedTokensConfig(size=8), counter)
    assert all(c.text.strip() for c in result.chunks)
    assert result.dropped_empty >= 1


def test_C5_markdown_keeps_table_and_code_block_whole(counter: TiktokenCounter) -> None:
    text = (
        "# Guide\n\nIntro paragraph.\n\n## Results\n\n"
        "| model | hit@5 |\n|---|---|\n| bm25 | 0.71 |\n| dense | 0.80 |\n\n"
        "```python\ndef f(x):\n\n    return x + 1\n```\n\n"
        "- first item\n- second item\n  continued\n"
    )
    doc = make_doc(text, "guide.md")
    chunks = chunk_document(doc, MarkdownConfig(size=40), counter).chunks
    _assert_offsets(doc, chunks)
    table = text.index("| model")
    table_end = text.index("| dense | 0.80 |") + len("| dense | 0.80 |")
    assert any(c.start <= table and c.end >= table_end for c in chunks)
    code = text.index("```python")
    code_end = text.index("```", code + 3) + 3
    assert any(c.start <= code and c.end >= code_end for c in chunks)
    paths = {c.metadata["heading_path"] for c in chunks}
    assert "Guide > Results" in paths


def test_markdown_sections_track_heading_path() -> None:
    text = "# A\n\ntext\n\n## B\n\nmore\n\n### C\n\ndeep\n\n## D\n\nlast\n"
    paths = [s.heading_path for s in markdown_sections(text)]
    assert paths == [("A",), ("A", "B"), ("A", "B", "C"), ("A", "D")]


def test_markdown_unclosed_fence_runs_to_end(counter: TiktokenCounter) -> None:
    doc = make_doc("# T\n\n```\ncode without end\nmore code\n")
    chunks = chunk_document(doc, MarkdownConfig(size=50), counter).chunks
    assert chunks[-1].text.endswith("more code")


def test_large_markdown_block_falls_back_to_smaller_units(counter: TiktokenCounter) -> None:
    rows = "\n".join(f"| row {i} | value {i} |" for i in range(80))
    doc = make_doc(f"# Big table\n\n{rows}\n", "t.md")
    chunks = chunk_document(doc, MarkdownConfig(size=30), counter).chunks
    assert len(chunks) > 3
    _assert_offsets(doc, chunks)


def test_recursive_prefers_paragraph_boundaries(counter: TiktokenCounter) -> None:
    doc = make_doc(PROSE)
    chunks = chunk_document(doc, RecursiveConfig(size=40), counter).chunks
    para_starts = {0, PROSE.index("The second"), PROSE.index("¿Funciona")}
    assert {c.start for c in chunks} <= para_starts | {s for s, _ in sentence_spans(PROSE)}


def test_C6_chunks_over_model_limit_are_reported_or_fatal(counter: TiktokenCounter) -> None:
    doc = make_doc(PROSE)
    chunks = chunk_document(doc, RecursiveConfig(size=40), counter).chunks
    report = check_max_length(chunks, max_tokens=10, counter=counter)
    assert report.over_limit > 0
    assert "reads at most 10 tokens" in report.message()
    with pytest.raises(ChunkTooLongError):
        check_max_length(chunks, max_tokens=10, counter=counter, policy="fail")
    assert check_max_length(chunks, max_tokens=10_000, counter=counter).over_limit == 0


def test_E1_span_labels_survive_chunker_change(counter: TiktokenCounter) -> None:
    doc = make_doc(PROSE)
    answer = "Small chunks are precise."
    start = doc.text.index(answer)
    label = gold(doc.doc_id, start, start + len(answer))
    configs = [
        FixedTokensConfig(size=10),
        FixedTokensConfig(size=40, overlap=10),
        SentenceConfig(max_tokens=20),
        RecursiveConfig(size=60),
    ]
    for config in configs:
        chunks = chunk_document(doc, config, counter).chunks
        # The same label scores every chunker: retrieve the chunk containing the answer.
        best = next(c for c in chunks if c.start <= start < c.end)
        r = [
            RankedChunk(
                rank=1,
                chunk_id=best.chunk_id,
                doc_id=doc.doc_id,
                start=best.start,
                end=best.end,
                score=1.0,
            )
        ]
        matches = match_ranking(r, [label], k=1, min_overlap=0.5)
        assert score_question(matches, 1, 1).hit == 1.0, config
    ids_a = {c.chunk_id for c in chunk_document(doc, configs[0], counter).chunks}
    ids_b = {c.chunk_id for c in chunk_document(doc, configs[1], counter).chunks}
    assert not ids_a & ids_b  # chunk ids change with the chunker; spans do not


def test_chunk_ids_are_deterministic(counter: TiktokenCounter) -> None:
    doc = make_doc(PROSE)
    cfg = SentenceConfig(max_tokens=20)
    a = [c.chunk_id for c in chunk_document(doc, cfg, counter).chunks]
    b = [c.chunk_id for c in chunk_document(doc, cfg, counter).chunks]
    assert a == b


def test_chunk_corpus_combines_documents(counter: TiktokenCounter) -> None:
    docs = [make_doc("First document text.", "a"), make_doc("Second one.", "b")]
    result = chunk_corpus(docs, FixedTokensConfig(size=50), counter)
    assert {c.doc_id for c in result.chunks} == {d.doc_id for d in docs}


def test_C7_token_offsets_never_split_a_code_point(counter: TiktokenCounter) -> None:
    text = "café 🚀🚀 niño 𝔘𝔫𝔦𝔠𝔬𝔡𝔢 e\u0301"
    spans = counter.char_spans(text)
    assert spans[0][0] == 0
    assert spans[-1][1] == len(text)
    for s, e in spans:
        text[s:e].encode("utf-8")  # would raise on a lone surrogate; str slicing is per code point
        assert 0 <= s < e <= len(text)
