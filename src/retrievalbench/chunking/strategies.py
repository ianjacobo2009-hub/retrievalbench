"""The four chunking strategies. Each returns spans into canonical text."""

from __future__ import annotations

from collections.abc import Callable

from retrievalbench.chunking.base import (
    ChunkingResult,
    Span,
    build_chunks,
    pack_units,
    split_to_fit,
    token_windows,
)
from retrievalbench.chunking.markdown import markdown_sections
from retrievalbench.chunking.tokens import TokenCounter, default_counter
from retrievalbench.config import (
    ChunkerConfig,
    FixedTokensConfig,
    MarkdownConfig,
    RecursiveConfig,
    SentenceConfig,
)
from retrievalbench.models import Document
from retrievalbench.textspans import paragraph_spans, sentence_spans, word_spans


def fixed_token_spans(text: str, cfg: FixedTokensConfig, counter: TokenCounter) -> list[Span]:
    return token_windows(text, (0, len(text)), cfg.size, cfg.overlap, counter)


def sentence_packed_spans(text: str, cfg: SentenceConfig, counter: TokenCounter) -> list[Span]:
    # Sentences longer than the budget are rare but real (legal text, lists without
    # punctuation); they get token windows instead of being silently oversized.
    units = split_to_fit(text, sentence_spans(text), cfg.max_tokens, counter)
    return pack_units(text, units, cfg.max_tokens, counter, cfg.overlap_sentences)


_Splitter = Callable[[str, int, int], list[Span]]
# Coarsest first: keep paragraphs whole if possible, then sentences, then words.
_LEVELS: tuple[_Splitter, ...] = (paragraph_spans, sentence_spans, word_spans)


def _recursive_units(
    text: str, span: Span, size: int, counter: TokenCounter, level: int
) -> list[Span]:
    s, e = span
    if counter.count(text[s:e]) <= size:
        return [span]
    if level >= len(_LEVELS):
        return token_windows(text, span, size, 0, counter)
    pieces = _LEVELS[level](text, s, e)
    if len(pieces) <= 1:
        return _recursive_units(text, span, size, counter, level + 1)
    units: list[Span] = []
    for piece in pieces:
        units.extend(_recursive_units(text, piece, size, counter, level + 1))
    return units


def recursive_spans(text: str, cfg: RecursiveConfig, counter: TokenCounter) -> list[Span]:
    units = _recursive_units(text, (0, len(text)), cfg.size, counter, 0)
    return pack_units(text, units, cfg.size, counter)


def chunk_document(
    doc: Document, config: ChunkerConfig, counter: TokenCounter | None = None
) -> ChunkingResult:
    counter = counter or default_counter()
    text = doc.text
    config_hash = config.config_hash()
    if isinstance(config, FixedTokensConfig):
        spans = fixed_token_spans(text, config, counter)
    elif isinstance(config, SentenceConfig):
        spans = sentence_packed_spans(text, config, counter)
    elif isinstance(config, RecursiveConfig):
        spans = recursive_spans(text, config, counter)
    else:
        return _chunk_markdown(doc, config, counter, config_hash)
    return build_chunks(doc, spans, config_hash, counter)


def _chunk_markdown(
    doc: Document, cfg: MarkdownConfig, counter: TokenCounter, config_hash: str
) -> ChunkingResult:
    spans: list[Span] = []
    metadata: list[dict[str, str]] = []
    for section in markdown_sections(doc.text):
        units: list[Span] = []
        for block in section.blocks:
            # C5: a table, code block or list stays whole when it fits; only blocks
            # larger than the budget are split, and then on the gentlest boundary.
            units.extend(_recursive_units(doc.text, block, cfg.size, counter, 0))
        for span in pack_units(doc.text, units, cfg.size, counter):
            spans.append(span)
            metadata.append({"heading_path": " > ".join(section.heading_path)})
    return build_chunks(doc, spans, config_hash, counter, metadata)


def chunk_corpus(
    documents: list[Document], config: ChunkerConfig, counter: TokenCounter | None = None
) -> ChunkingResult:
    total = ChunkingResult()
    for doc in documents:
        part = chunk_document(doc, config, counter)
        total.chunks.extend(part.chunks)
        total.dropped_empty += part.dropped_empty
    return total
