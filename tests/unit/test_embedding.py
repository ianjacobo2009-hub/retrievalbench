from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from retrievalbench.embedding import Embedder, HashEncoder, get_spec, l2_normalize
from retrievalbench.embedding.backends import OpenAIEncoder, SentenceTransformerEncoder, SetupError
from retrievalbench.embedding.registry import REGISTRY, UnknownModelError, language_mismatch
from retrievalbench.store.db import connect


class RecordingEncoder:
    """Remembers exactly what strings reached the model."""

    def __init__(self, dim: int = 8) -> None:
        self.seen: list[str] = []
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        self.seen.extend(texts)
        return np.asarray([[len(t) + 1.0] * self.dim for t in texts], dtype=np.float32)


def test_M1_registry_prefixes_are_applied_to_queries_and_passages() -> None:
    spec = get_spec("multilingual-e5-small")
    enc = RecordingEncoder()
    emb = Embedder(spec, enc)
    emb.embed_queries(["what is bm25"])
    emb.embed_passages(["bm25 is a ranking function"])
    assert enc.seen == ["query: what is bm25", "passage: bm25 is a ranking function"]
    bge = Embedder(get_spec("bge-small-en"), RecordingEncoder())
    bge.embed_queries(["q"])
    assert bge._encoder.seen[0].startswith("Represent this sentence")  # type: ignore[attr-defined]


def test_M2_vectors_are_normalized_to_unit_length() -> None:
    emb = Embedder(get_spec("minilm"), RecordingEncoder(dim=384))
    vectors = emb.embed_passages(["a", "longer text", ""])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


def test_M2_zero_vector_stays_zero_not_nan() -> None:
    out = l2_normalize(np.zeros((1, 4), dtype=np.float32))
    assert not np.isnan(out).any()


def test_M3_cache_key_includes_revision_and_prefix(tmp_path: Path) -> None:
    conn = connect(tmp_path / "db.sqlite")
    spec = get_spec("fake-hash")
    enc = RecordingEncoder(dim=spec.dim)
    emb = Embedder(spec, enc, conn)
    emb.embed_passages(["same text"])
    emb.embed_passages(["same text"])
    assert len(enc.seen) == 1  # second call served from cache
    emb.embed_queries(["same text"])  # different prefix: a different vector
    assert len(enc.seen) == 2
    newer = spec.__class__(**{**spec.__dict__, "revision": "2"})
    Embedder(newer, enc, conn).embed_passages(["same text"])  # model update
    assert len(enc.seen) == 3


def test_cache_returns_identical_vectors(tmp_path: Path) -> None:
    conn = connect(tmp_path / "db.sqlite")
    spec = get_spec("fake-hash")
    first = Embedder(spec, HashEncoder(spec.dim), conn).embed_passages(["alpha beta", "gamma"])
    second = Embedder(spec, HashEncoder(spec.dim), conn).embed_passages(["gamma", "alpha beta"])
    assert np.array_equal(first[::-1], second)


def test_duplicate_texts_are_encoded_once() -> None:
    enc = RecordingEncoder()
    Embedder(get_spec("fake-hash"), enc).embed_passages(["x", "x", "y"])
    assert len(enc.seen) == 2


def test_M4_out_of_memory_halves_the_batch_and_continues() -> None:
    class Fragile(RecordingEncoder):
        def encode(self, texts: list[str]) -> np.ndarray:
            if len(texts) > 16:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")
            return super().encode(texts)

    emb = Embedder(get_spec("fake-hash"), Fragile(dim=256))
    vectors = emb.embed_passages([f"text {i}" for i in range(100)])
    assert vectors.shape == (100, 256)
    assert emb.batch_size == 16


def test_M4_other_runtime_errors_are_not_swallowed() -> None:
    class Broken(RecordingEncoder):
        def encode(self, texts: list[str]) -> np.ndarray:
            raise RuntimeError("shape mismatch")

    with pytest.raises(RuntimeError, match="shape mismatch"):
        Embedder(get_spec("fake-hash"), Broken()).embed_passages(["a"])


class _Response(io.BytesIO):
    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_M5_rate_limits_are_retried_with_bounded_jittered_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key-000000")
    calls = {"n": 0}
    sleeps: list[float] = []

    def opener(request: Any, timeout: float) -> _Response:
        calls["n"] += 1
        if calls["n"] <= 3:
            raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", {}, None)  # type: ignore[arg-type]
        body = {
            "data": [{"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}]
        }
        return _Response(json.dumps(body).encode())

    enc = OpenAIEncoder(get_spec("openai-3-small"), sleep=sleeps.append, opener=opener)
    out = enc.encode(["a", "b"])
    assert out.tolist() == [[1.0, 0.0], [0.0, 1.0]]  # reordered by index
    assert len(sleeps) == 3
    assert all(0 <= s <= 2.0**i for i, s in enumerate(sleeps))


def test_M5_non_retryable_error_stops_with_a_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key-000000")

    def opener(request: Any, timeout: float) -> _Response:
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)  # type: ignore[arg-type]

    with pytest.raises(SetupError, match="HTTP 401"):
        OpenAIEncoder(get_spec("openai-3-small"), sleep=lambda s: None, opener=opener).encode(["a"])


def test_M5_timeouts_give_up_after_max_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key-000000")

    def opener(request: Any, timeout: float) -> _Response:
        raise TimeoutError

    sleeps: list[float] = []
    enc = OpenAIEncoder(get_spec("openai-3-small"), sleep=sleeps.append, opener=opener)
    with pytest.raises(SetupError, match="unreachable"):
        enc.encode(["a"])
    assert len(sleeps) == OpenAIEncoder.MAX_RETRIES


def test_missing_api_key_is_an_environment_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SetupError, match="OPENAI_API_KEY"):
        OpenAIEncoder(get_spec("openai-3-small"))


def test_M6_missing_local_model_says_how_to_download(monkeypatch: pytest.MonkeyPatch) -> None:
    st = pytest.importorskip("sentence_transformers")

    def unavailable(*args: object, **kwargs: object) -> None:
        assert kwargs["local_files_only"] is True  # offline unless asked
        raise OSError("not in cache")

    monkeypatch.setattr(st, "SentenceTransformer", unavailable)
    with pytest.raises(SetupError, match="doctor --download"):
        SentenceTransformerEncoder(get_spec("minilm"))


def test_M6_every_local_model_has_a_pinned_commit_revision() -> None:
    for spec in REGISTRY.values():
        if spec.provider == "local":
            assert len(spec.revision) == 40
            int(spec.revision, 16)


def test_M7_language_mismatch_is_detected() -> None:
    assert language_mismatch(get_spec("minilm"), {"en", "es"}) == {"es"}
    assert language_mismatch(get_spec("multilingual-e5-small"), {"en", "es"}) == set()
    assert language_mismatch(get_spec("minilm"), {"unknown"}) == set()


def test_unknown_model_lists_known_ones() -> None:
    with pytest.raises(UnknownModelError, match="minilm"):
        get_spec("gpt-embed-9000")


def test_hash_encoder_puts_shared_words_closer() -> None:
    enc = HashEncoder(256)
    q, related, unrelated = l2_normalize(
        enc.encode(["q: tides moon gravity", "p: the moon causes tides", "p: coffee beans roast"])
    )
    assert float(q @ related) > float(q @ unrelated)
