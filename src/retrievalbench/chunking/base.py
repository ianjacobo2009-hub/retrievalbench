"""Shared building blocks: turning spans into Chunks, packing small units, and
splitting units that are too large."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from retrievalbench.chunking.tokens import TokenCounter
from retrievalbench.models import Chunk, Document, short_hash

Span = tuple[int, int]


@dataclass
class ChunkingResult:
    chunks: list[Chunk] = field(default_factory=list)
    # C3: whitespace-only windows are dropped, but counted so the report can show them.
    dropped_empty: int = 0


def trim_span(text: str, start: int, end: int) -> Span:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def build_chunks(
    doc: Document,
    spans: Iterable[Span],
    config_hash: str,
    counter: TokenCounter,
    metadata: Sequence[dict[str, str]] | None = None,
) -> ChunkingResult:
    result = ChunkingResult()
    seen: set[Span] = set()
    for i, (raw_start, raw_end) in enumerate(spans):
        start, end = trim_span(doc.text, raw_start, raw_end)
        if end <= start:
            result.dropped_empty += 1
            continue
        if (start, end) in seen:  # overlapping windows can trim to the same span
            continue
        seen.add((start, end))
        text = doc.text[start:end]
        result.chunks.append(
            Chunk(
                chunk_id=short_hash(doc.doc_id, str(start), str(end), config_hash),
                doc_id=doc.doc_id,
                start=start,
                end=end,
                text=text,
                token_count=counter.count(text),
                metadata=metadata[i] if metadata else {},
            )
        )
    return result


def token_windows(
    text: str, span: Span, size: int, overlap: int, counter: TokenCounter
) -> list[Span]:
    """Fixed-size token windows inside `span`, as character spans of `text`."""
    s, e = span
    tokens = [(s + a, s + b) for a, b in counter.char_spans(text[s:e])]
    if not tokens:
        return []
    step = size - overlap
    windows: list[Span] = []
    for i in range(0, len(tokens), step):
        window = tokens[i : i + size]
        windows.append((window[0][0], window[-1][1]))
        if i + size >= len(tokens):
            break
    return windows


def pack_units(
    text: str,
    units: Sequence[Span],
    max_tokens: int,
    counter: TokenCounter,
    overlap_units: int = 0,
) -> list[Span]:
    """Greedily merge consecutive units into spans of at most `max_tokens`.

    Token counts are estimated as the sum of the units plus the gaps between them.
    BPE almost never produces more tokens for a concatenation than for its parts, so
    the estimate is a safe upper bound, and it avoids re-tokenizing every candidate
    chunk. Exact counts are recorded on the final chunks.
    """
    if not units:
        return []
    unit_tokens = [counter.count(text[s:e]) for s, e in units]
    gap_tokens = [
        counter.count(text[units[i - 1][1] : units[i][0]]) if i else 0 for i in range(len(units))
    ]
    packed: list[Span] = []
    first = 0
    while first < len(units):
        total = unit_tokens[first]
        last = first
        while last + 1 < len(units):
            candidate = total + gap_tokens[last + 1] + unit_tokens[last + 1]
            if candidate > max_tokens:
                break
            total = candidate
            last += 1
        packed.append((units[first][0], units[last][1]))
        if last + 1 >= len(units):
            break
        # Overlap repeats the tail units of this chunk, but the start must always
        # advance or the loop would never end (C2).
        first = max(first + 1, last + 1 - overlap_units)
    return packed


def split_to_fit(
    text: str, units: Sequence[Span], max_tokens: int, counter: TokenCounter
) -> list[Span]:
    """Replace any unit longer than `max_tokens` with token windows that fit."""
    out: list[Span] = []
    for span in units:
        if counter.count(text[span[0] : span[1]]) <= max_tokens:
            out.append(span)
        else:
            out.extend(token_windows(text, span, max_tokens, 0, counter))
    return out
