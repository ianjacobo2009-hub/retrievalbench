"""Rule-based sentence and paragraph boundaries, returned as character spans.

A heavier NLP sentence splitter would add a large dependency for a marginal gain;
chunkers only need boundaries that are right most of the time and never cut a
word, and every span here starts and ends on a word boundary.
"""

from __future__ import annotations

import re

# Abbreviations that end in a period but rarely end a sentence (English + Spanish).
_ABBREVIATIONS = frozenset(
    [
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "sra",
        "srta",
        "dra",
        "st",
        "vs",
        "etc",
        "e.g",
        "i.e",
        "cf",
        "fig",
        "no",
        "núm",
        "pág",
        "approx",
        "inc",
        "ltd",
        "co",
        "jr",
        "av",
        "ud",
        "uds",
    ]
)

# Terminal punctuation, optional closing quotes/brackets, then whitespace.
# Curly quotes are intentional: they close quoted sentences in real prose.
_SENTENCE_END = re.compile(r"[.!?…]+[\"'”’»)\]]*(?=\s)")  # noqa: RUF001
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
_WORD = re.compile(r"\S+")


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def paragraph_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    end = len(text) if end is None else end
    spans: list[tuple[int, int]] = []
    cursor = start
    for match in _PARAGRAPH_BREAK.finditer(text, start, end):
        s, e = _trim(text, cursor, match.start())
        if e > s:
            spans.append((s, e))
        cursor = match.end()
    s, e = _trim(text, cursor, end)
    if e > s:
        spans.append((s, e))
    return spans


def _ends_with_abbreviation(text: str, punct_start: int) -> bool:
    word_start = punct_start
    while word_start > 0 and not text[word_start - 1].isspace():
        word_start -= 1
    word = text[word_start:punct_start].casefold().strip("(\"'¿¡")
    # Single letters ("J. R. R.") are initials, not sentence ends.
    return word in _ABBREVIATIONS or (len(word) == 1 and word.isalpha())


def sentence_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    """Sentences within [start, end). Paragraph breaks always end a sentence."""
    spans: list[tuple[int, int]] = []
    for p_start, p_end in paragraph_spans(text, start, end):
        cursor = p_start
        for match in _SENTENCE_END.finditer(text, p_start, p_end):
            if match.group().startswith(".") and _ends_with_abbreviation(text, match.start()):
                continue
            s, e = _trim(text, cursor, match.end())
            if e > s:
                spans.append((s, e))
            cursor = match.end()
        s, e = _trim(text, cursor, p_end)
        if e > s:
            spans.append((s, e))
    return spans


def word_spans(text: str, start: int = 0, end: int | None = None) -> list[tuple[int, int]]:
    end = len(text) if end is None else end
    return [m.span() for m in _WORD.finditer(text, start, end)]
