"""Raw encoders. They turn already-prefixed strings into float32 vectors and know
nothing about caching, prefixes or normalization; `cache.Embedder` adds those."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from itertools import pairwise
from typing import Any, Protocol

import numpy as np

from retrievalbench._types import FloatArray
from retrievalbench.embedding.registry import ModelSpec


class SetupError(Exception):
    """Missing model, missing key or no network: exit code 2, with a next step."""


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> FloatArray: ...


_TOKEN = re.compile(r"\w+", re.UNICODE)


class HashEncoder:
    """Deterministic bag-of-words vectors from hashed tokens and bigrams.

    Used by tests and the CI integration run: it needs no download, runs in
    milliseconds and still ranks passages that share words with the query higher,
    so the pipeline produces meaningful, reproducible numbers.
    """

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, 1.0 if (value >> 63) & 1 else -1.0

    def encode(self, texts: list[str]) -> FloatArray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            # Strip the model prefix shape ("q: ", "p: ") so queries and passages
            # share a space, like a real asymmetric model would after training.
            words = [w.lower() for w in _TOKEN.findall(text.split(": ", 1)[-1])]
            features = words + [f"{a} {b}" for a, b in pairwise(words)]
            for feature in features:
                index, sign = self._bucket(feature)
                out[row, index] += sign
        return out


class SentenceTransformerEncoder:
    def __init__(self, spec: ModelSpec, allow_download: bool = False) -> None:
        # Tokenizer threads plus a later fork (multiprocessing in a dependency)
        # print a deadlock warning; batching already keeps the CPU busy.
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise SetupError(
                "local embedding models need the optional dependencies; run `uv sync --extra local`"
            ) from exc
        try:
            # Offline by default: a run must not reach the network unless asked to.
            self._model = SentenceTransformer(
                spec.model_id,
                revision=spec.revision,
                device="cpu",
                local_files_only=not allow_download,
            )
        except OSError as exc:
            raise SetupError(
                f"model {spec.name} ({spec.model_id}@{spec.revision[:8]}) is not available "
                "locally. Download it once with `retrievalbench doctor --download`."
            ) from exc
        self._model.max_seq_length = spec.max_tokens

    def count_tokens(self, text: str) -> int:
        """Tokens as this model counts them, without special tokens (C6)."""
        return len(self._model.tokenizer.tokenize(text))

    def encode(self, texts: list[str]) -> FloatArray:
        vectors = self._model.encode(
            texts, batch_size=len(texts), convert_to_numpy=True, normalize_embeddings=False
        )
        return np.asarray(vectors, dtype=np.float32)


Sleep = Callable[[float], None]


class OpenAIEncoder:
    """OpenAI-compatible embeddings endpoint, used only when a key is configured.

    Retries 429, 5xx and timeouts with exponential backoff and full jitter, so many
    clients retrying at once do not hit the API in lockstep (M5).
    """

    MAX_RETRIES = 6

    def __init__(
        self,
        spec: ModelSpec,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str = "https://api.openai.com/v1",
        sleep: Sleep = time.sleep,
        opener: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        key = os.environ.get(api_key_env)
        if not key:
            raise SetupError(
                f"{spec.name} needs the {api_key_env} environment variable. Set it in your "
                "shell or a .env file (see .env.example); keys are never read from config."
            )
        self._spec = spec
        self._key = key
        self._url = f"{base_url.rstrip('/')}/embeddings"
        self._sleep = sleep
        self._open = opener

    def _post(self, texts: list[str]) -> dict[str, Any]:
        body = json.dumps({"model": self._spec.model_id, "input": texts}).encode("utf-8")
        request = urllib.request.Request(
            self._url,
            data=body,
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
        )
        with self._open(request, timeout=60) as response:
            result: dict[str, Any] = json.loads(response.read())
            return result

    def encode(self, texts: list[str]) -> FloatArray:
        for attempt in range(self.MAX_RETRIES + 1):
            try:
                payload = self._post(texts)
                rows = sorted(payload["data"], key=lambda d: d["index"])
                return np.asarray([r["embedding"] for r in rows], dtype=np.float32)
            except urllib.error.HTTPError as exc:
                retryable = exc.code == 429 or exc.code >= 500
                if not retryable or attempt == self.MAX_RETRIES:
                    raise SetupError(
                        f"embedding API returned HTTP {exc.code}; check the key and quota"
                    ) from None
            except (TimeoutError, urllib.error.URLError) as exc:
                if attempt == self.MAX_RETRIES:
                    raise SetupError(f"embedding API unreachable: {exc}") from None
            self._sleep(random.uniform(0, min(60.0, 2.0**attempt)))
        raise AssertionError("unreachable")


def make_encoder(spec: ModelSpec, allow_download: bool = False) -> Encoder:
    if spec.provider == "fake":
        return HashEncoder(spec.dim)
    if spec.provider == "local":
        return SentenceTransformerEncoder(spec, allow_download)
    if spec.provider == "openai":
        return OpenAIEncoder(spec)
    raise SetupError(f"unknown provider {spec.provider!r} for model {spec.name}")
