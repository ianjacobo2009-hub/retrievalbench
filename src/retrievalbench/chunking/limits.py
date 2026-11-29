"""Check chunks against an embedding model's maximum input length (C6).

Most embedding libraries truncate over-long input without saying so, which makes
the tail of a chunk invisible to dense retrieval while BM25 still sees it. That
skews comparisons, so over-length chunks are counted and either reported or fatal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from retrievalbench.chunking.tokens import TokenCounter
from retrievalbench.models import Chunk


class ChunkTooLongError(Exception):
    pass


@dataclass(frozen=True)
class LengthReport:
    max_tokens: int
    over_limit: int
    total: int
    longest: int

    def message(self, model: str = "The model") -> str:
        return (
            f"{model} reads at most {self.max_tokens} tokens, but {self.over_limit} of "
            f"{self.total} chunks are longer (the longest has {self.longest}). It ignores "
            "the end of those chunks, which lowers its score. A smaller chunk size avoids this."
        )


def check_max_length(
    chunks: list[Chunk],
    max_tokens: int,
    counter: TokenCounter,
    policy: Literal["warn", "fail"] = "warn",
) -> LengthReport:
    # Counted with the model's own tokenizer, since that is what truncates.
    lengths = [counter.count(c.text) for c in chunks]
    report = LengthReport(
        max_tokens=max_tokens,
        over_limit=sum(n > max_tokens for n in lengths),
        total=len(chunks),
        longest=max(lengths, default=0),
    )
    if report.over_limit and policy == "fail":
        raise ChunkTooLongError(report.message())
    return report
