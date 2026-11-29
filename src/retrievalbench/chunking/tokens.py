"""Token counting with character offsets.

Chunk sizes are measured in cl100k_base tokens so that "size 256" means the same
thing for every chunker and every language. Chunk boundaries, however, are always
expressed as character offsets into canonical text.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Protocol

import tiktoken

ENCODING_NAME = "cl100k_base"


class TokenCounter(Protocol):
    def count(self, text: str) -> int: ...

    def char_spans(self, text: str) -> list[tuple[int, int]]:
        """Character (start, end) for each token, in order, covering the whole text."""
        ...


class TiktokenCounter:
    def __init__(self, encoding_name: str = ENCODING_NAME) -> None:
        self._enc = tiktoken.get_encoding(encoding_name)

    def count(self, text: str) -> int:
        return len(self._enc.encode(text, disallowed_special=()))

    def char_spans(self, text: str) -> list[tuple[int, int]]:
        tokens = self._enc.encode(text, disallowed_special=())
        floor, is_boundary = _byte_to_char_maps(text)
        spans: list[tuple[int, int]] = []
        byte_pos = 0
        for token in tokens:
            n = len(self._enc.decode_single_token_bytes(token))
            b0, b1 = byte_pos, byte_pos + n
            byte_pos = b1
            # A byte-level token can end inside a multi-byte character (emoji, some
            # accents). Widen to whole characters so offsets never split a code point.
            c0 = floor[b0]
            c1 = floor[b1] if is_boundary[b1] else floor[b1] + 1
            spans.append((c0, c1))
        return spans


def _byte_to_char_maps(text: str) -> tuple[list[int], list[bool]]:
    floor: list[int] = []
    is_boundary: list[bool] = []
    for i, ch in enumerate(text):
        width = len(ch.encode("utf-8"))
        floor.extend([i] * width)
        is_boundary.extend([True] + [False] * (width - 1))
    floor.append(len(text))
    is_boundary.append(True)
    return floor, is_boundary


@lru_cache(maxsize=1)
def default_counter() -> TiktokenCounter:
    return TiktokenCounter()
