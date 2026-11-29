"""Optional cross-encoder reranking of a first-stage candidate list.

Cross-encoders read query and chunk together up to a fixed length and drop the
rest without warning. If the answer sits in the dropped tail, the reranker demotes
a correct chunk. Truncations are counted per run and reported (R5).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from retrievalbench.log import get_logger
from retrievalbench.models import Chunk, RankedChunk
from retrievalbench.retrieval.base import Retriever

log = get_logger("rerank")

ScoreFn = Callable[[str, list[str]], list[float]]
TokenCount = Callable[[str], int]


@dataclass
class RerankStats:
    pairs: int = 0
    truncated: int = 0


class Reranker:
    def __init__(
        self,
        first_stage: Retriever,
        chunks: Sequence[Chunk],
        score: ScoreFn,
        count_tokens: TokenCount,
        max_tokens: int,
        candidates: int = 50,
    ) -> None:
        self._first = first_stage
        self._text = {c.chunk_id: c.text for c in chunks}
        self._score = score
        self._count = count_tokens
        self._max_tokens = max_tokens
        self._candidates = candidates
        self.stats = RerankStats()

    def search(self, queries: list[str], k: int) -> list[list[RankedChunk]]:
        first = self._first.search(queries, max(k, self._candidates))
        results = []
        for query, candidates in zip(queries, first, strict=True):
            texts = [self._text[c.chunk_id] for c in candidates]
            budget = self._max_tokens - self._count(query)
            over = sum(self._count(t) > budget for t in texts)
            self.stats.pairs += len(texts)
            self.stats.truncated += over
            scores = self._score(query, texts) if texts else []
            order = sorted(
                range(len(candidates)), key=lambda i: (-scores[i], candidates[i].chunk_id)
            )[:k]
            results.append(
                [
                    candidates[i].model_copy(update={"rank": r, "score": float(scores[i])})
                    for r, i in enumerate(order, start=1)
                ]
            )
        if self.stats.truncated:
            log.warning(
                "reranker truncated %d of %d query-chunk pairs at %d tokens",
                self.stats.truncated,
                self.stats.pairs,
                self._max_tokens,
            )
        return results


def cross_encoder_scorer(model_id: str, max_tokens: int) -> tuple[ScoreFn, TokenCount]:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_id, max_length=max_tokens, device="cpu")

    def score(query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in model.predict([[query, t] for t in texts])]

    def count(text: str) -> int:
        return len(model.tokenizer.tokenize(text))

    return score, count
