"""Find an answer quote in a document and turn it into gold spans.

Quotes come from people or from an LLM, so they arrive with different whitespace,
curly quotes or a decomposed accent. Exact search runs first on canonical text; the
fuzzy fallback matches on a whitespace-collapsed copy and maps offsets back.
"""

from __future__ import annotations

import difflib
import re

from retrievalbench.ingest.canonical import canonicalize

DEFAULT_FUZZY_THRESHOLD = 0.9

_QUOTE_MAP = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "«": '"', "»": '"'})  # noqa: RUF001


def find_all(text: str, quote: str) -> list[tuple[int, int]]:
    """Every exact, non-overlapping occurrence of `quote` in `text`."""
    spans = []
    start = text.find(quote)
    while start != -1 and quote:
        spans.append((start, start + len(quote)))
        start = text.find(quote, start + len(quote))
    return spans


def _collapse(text: str) -> tuple[str, list[int]]:
    """Lowercased text with runs of whitespace collapsed to one space, plus, for each
    character of the result, its offset in the original."""
    out: list[str] = []
    mapping: list[int] = []
    previous_space = False
    for i, ch in enumerate(text.translate(_QUOTE_MAP)):
        if ch.isspace():
            if previous_space:
                continue
            out.append(" ")
            previous_space = True
        else:
            out.append(ch.lower())
            previous_space = False
        mapping.append(i)
    return "".join(out), mapping


def locate_quote(
    text: str, quote: str, fuzzy_threshold: float = DEFAULT_FUZZY_THRESHOLD
) -> list[tuple[int, int]]:
    """Spans for every place the quote occurs; empty if it cannot be found."""
    quote = canonicalize(quote).strip()
    if not quote:
        return []
    exact = find_all(text, quote)
    if exact:
        return exact

    collapsed, mapping = _collapse(text)
    needle, _ = _collapse(quote)
    needle = needle.strip()
    spans = [(mapping[s], mapping[e - 1] + 1) for s, e in find_all(collapsed, needle)]
    if spans:
        return spans
    return _fuzzy(text, collapsed, mapping, needle, fuzzy_threshold)


def _fuzzy(
    text: str, collapsed: str, mapping: list[int], needle: str, threshold: float
) -> list[tuple[int, int]]:
    # Anchor on the longest word of the quote to keep this from being O(n^2) over a
    # long document; only windows around anchor hits are scored.
    words = sorted(re.findall(r"\w+", needle), key=len, reverse=True)
    if not words:
        return []
    best: tuple[float, int, int] | None = None
    for anchor in re.finditer(re.escape(words[0]), collapsed):
        lo = max(0, anchor.start() - len(needle))
        window = collapsed[lo : anchor.end() + len(needle)]
        matcher = difflib.SequenceMatcher(None, window, needle, autojunk=False)
        block = matcher.find_longest_match(0, len(window), 0, len(needle))
        start = max(0, lo + block.a - block.b)
        candidate = collapsed[start : start + len(needle)]
        ratio = difflib.SequenceMatcher(None, candidate, needle, autojunk=False).ratio()
        if ratio >= threshold and (best is None or ratio > best[0]):
            best = (ratio, start, start + len(candidate))
    if best is None:
        return []
    _, s, e = best
    return [(mapping[s], mapping[e - 1] + 1)]
