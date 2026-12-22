"""The embedder the rest of the pipeline uses: prefixes, normalization, caching and
memory-adaptive batching around a raw encoder."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable

import numpy as np

from retrievalbench._types import FloatArray
from retrievalbench.embedding.backends import Encoder
from retrievalbench.embedding.registry import ModelSpec
from retrievalbench.log import get_logger
from retrievalbench.store.db import transaction

log = get_logger("embedding")

INITIAL_BATCH = 64


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def l2_normalize(vectors: FloatArray) -> FloatArray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    # A zero vector (empty text in some models) stays zero instead of becoming NaN.
    # Annotated so mypy keeps the array type: numpy 2's stubs type np.divide(..., out=...) as Any.
    out: FloatArray = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
    return out


def _is_out_of_memory(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()


class Embedder:
    def __init__(
        self,
        spec: ModelSpec,
        encoder: Encoder,
        conn: sqlite3.Connection | None = None,
        on_batch: Callable[[int], None] | None = None,
    ) -> None:
        self.spec = spec
        self._encoder = encoder
        self._conn = conn
        self._on_batch = on_batch
        self.batch_size = INITIAL_BATCH
        self.encoded_texts = 0  # cache misses actually sent to the model
        self.tokens_sent = 0

    def embed_queries(self, texts: list[str]) -> FloatArray:
        return self._embed(texts, self.spec.query_prefix)

    def embed_passages(self, texts: list[str]) -> FloatArray:
        return self._embed(texts, self.spec.passage_prefix)

    def _embed(self, texts: list[str], prefix: str) -> FloatArray:
        hashes = [text_sha256(t) for t in texts]
        found = self._lookup(prefix, set(hashes))
        missing = [i for i, h in enumerate(hashes) if h not in found]
        # Unique misses only: duplicate chunks are encoded once.
        todo: dict[str, str] = {hashes[i]: texts[i] for i in missing}
        if todo:
            self._encode_and_store(prefix, todo, found)
        out = np.stack([found[h] for h in hashes]) if texts else np.zeros((0, self.spec.dim))
        return out.astype(np.float32, copy=False)

    def _lookup(self, prefix: str, hashes: set[str]) -> dict[str, FloatArray]:
        if self._conn is None or not hashes:
            return {}
        found: dict[str, FloatArray] = {}
        ordered = sorted(hashes)
        for start in range(0, len(ordered), 900):  # stay under SQLite's variable limit
            batch = ordered[start : start + 900]
            marks = ",".join("?" * len(batch))
            rows = self._conn.execute(
                f"SELECT text_sha256, dim, vector FROM embeddings WHERE model=? AND revision=? "
                f"AND prefix=? AND text_sha256 IN ({marks})",
                [self.spec.model_id, self.spec.revision, prefix, *batch],
            )
            for row in rows:
                found[row["text_sha256"]] = np.frombuffer(row["vector"], dtype=np.float32)
        return found

    def _encode_and_store(
        self, prefix: str, todo: dict[str, str], found: dict[str, FloatArray]
    ) -> None:
        items = list(todo.items())
        position = 0
        while position < len(items):
            batch = items[position : position + self.batch_size]
            try:
                vectors = self._encoder.encode([prefix + text for _, text in batch])
            except (MemoryError, RuntimeError) as exc:
                if not _is_out_of_memory(exc) or self.batch_size == 1:
                    raise
                # M4: halve and retry the same batch instead of failing the run.
                self.batch_size = max(1, self.batch_size // 2)
                log.warning("out of memory while embedding; batch size now %d", self.batch_size)
                continue
            if self.spec.normalize:
                vectors = l2_normalize(vectors)
            self._store(prefix, batch, vectors)
            for (sha, _), vector in zip(batch, vectors, strict=True):
                found[sha] = vector
            self.encoded_texts += len(batch)
            self.tokens_sent += sum(len(text) // 4 + 1 for _, text in batch)
            position += len(batch)
            if self._on_batch:
                self._on_batch(len(batch))

    def _store(self, prefix: str, batch: list[tuple[str, str]], vectors: FloatArray) -> None:
        # Written per batch, so an interrupted run keeps everything encoded so far (O4).
        if self._conn is None:
            return
        rows = [
            (self.spec.model_id, self.spec.revision, prefix, sha, int(v.shape[0]), v.tobytes())
            for (sha, _), v in zip(batch, vectors.astype(np.float32), strict=True)
        ]
        with transaction(self._conn):
            self._conn.executemany(
                "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?, ?, ?)", rows
            )

    def estimated_cost_usd(self) -> float:
        return self.tokens_sent / 1_000_000 * self.spec.usd_per_million_tokens
