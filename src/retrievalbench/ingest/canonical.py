"""Turn raw file bytes into the one canonical text every offset refers to."""

from __future__ import annotations

import unicodedata


class UnreadableFileError(Exception):
    """The file cannot be benchmarked; the message says why, for the ingest report."""


# A NUL byte in the first few KB is the cheapest reliable sign of a binary file;
# valid UTF-8 text essentially never contains one.
_BINARY_SNIFF_BYTES = 8192


def canonicalize(text: str) -> str:
    """NFC + LF line endings. Called exactly once per document, at ingest (C4, C7).

    NFC matters for Spanish: "é" can arrive as one code point or as "e" plus a
    combining accent. If questions and documents disagree, exact quote matching
    and every offset after the accent silently drift.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text)


def decode_text_bytes(raw: bytes) -> str:
    if b"\x00" in raw[:_BINARY_SNIFF_BYTES]:
        raise UnreadableFileError("looks binary (contains NUL bytes)")
    try:
        # utf-8-sig strips a leading BOM if present and is a no-op otherwise.
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UnreadableFileError(
            f"not valid UTF-8 at byte {exc.start}; re-save the file as UTF-8"
        ) from exc
