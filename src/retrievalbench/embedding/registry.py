"""Every embedding model the tool knows, with the settings it must be used with.

Model names appear nowhere else in the code. Prefixes matter: E5 models are trained
with "query: " and "passage: ", and BGE with an instruction before queries. Leaving
them out silently costs several points of recall (M1).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str  # "local", "openai" or "fake"
    model_id: str
    # Pinned so a model update on the hub cannot change results between runs (M6).
    revision: str
    dim: int
    max_tokens: int
    query_prefix: str = ""
    passage_prefix: str = ""
    normalize: bool = True
    languages: frozenset[str] = field(default_factory=lambda: frozenset({"en"}))
    usd_per_million_tokens: float = 0.0
    # What people see in reports and the app.
    display: str = ""


REGISTRY: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in [
        ModelSpec(
            name="minilm",
            display="MiniLM",
            provider="local",
            model_id="sentence-transformers/all-MiniLM-L6-v2",
            revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            dim=384,
            max_tokens=256,
        ),
        ModelSpec(
            name="bge-small-en",
            display="BGE small",
            provider="local",
            model_id="BAAI/bge-small-en-v1.5",
            revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            dim=384,
            max_tokens=512,
            query_prefix="Represent this sentence for searching relevant passages: ",
        ),
        ModelSpec(
            name="multilingual-e5-small",
            display="Multilingual E5 small",
            provider="local",
            model_id="intfloat/multilingual-e5-small",
            revision="614241f622f53c4eeff9890bdc4f31cfecc418b3",
            dim=384,
            max_tokens=512,
            query_prefix="query: ",
            passage_prefix="passage: ",
            # Trained on ~100 languages; listed here are the ones ingest can detect.
            languages=frozenset({"en", "es"}),
        ),
        ModelSpec(
            name="openai-3-small",
            display="OpenAI 3 small",
            provider="openai",
            model_id="text-embedding-3-small",
            revision="text-embedding-3-small",
            dim=1536,
            max_tokens=8191,
            languages=frozenset({"en", "es"}),
            usd_per_million_tokens=0.02,
        ),
        ModelSpec(
            name="fake-hash",
            display="Hash test model",
            provider="fake",
            model_id="fake-hash",
            revision="1",
            dim=256,
            max_tokens=100_000,
            query_prefix="q: ",
            passage_prefix="p: ",
            languages=frozenset({"en", "es", "unknown"}),
        ),
    ]
}


class UnknownModelError(KeyError):
    pass


def get_spec(name: str) -> ModelSpec:
    try:
        return REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(REGISTRY))
        raise UnknownModelError(
            f"unknown embedding model {name!r}; known models: {known}"
        ) from None


def language_mismatch(spec: ModelSpec, document_languages: set[str]) -> set[str]:
    """Document languages the model was not trained for (M7). "unknown" is ignored."""
    return {lang for lang in document_languages if lang != "unknown"} - spec.languages
