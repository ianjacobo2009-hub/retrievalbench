"""Validated configuration models.

Validation happens here, at the boundary, so stage code can assume sane values.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class _Config(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    def config_hash(self) -> str:
        """Hash of the full parameter set; part of every chunk id and cache key."""
        canonical = self.model_dump_json(exclude_none=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class FixedTokensConfig(_Config):
    kind: Literal["fixed_tokens"] = "fixed_tokens"
    size: int = Field(gt=0)
    overlap: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _overlap_below_half(self) -> Self:
        # C2: with overlap >= size the window never advances; above size / 2 every
        # token lands in three or more chunks, which mostly measures duplication.
        if self.overlap * 2 >= self.size:
            raise ValueError(
                f"overlap ({self.overlap}) must be less than half of size ({self.size})"
            )
        return self


class SentenceConfig(_Config):
    kind: Literal["sentence"] = "sentence"
    max_tokens: int = Field(gt=0)
    overlap_sentences: int = Field(default=0, ge=0, le=3)


class RecursiveConfig(_Config):
    kind: Literal["recursive"] = "recursive"
    size: int = Field(gt=0)


class MarkdownConfig(_Config):
    kind: Literal["markdown"] = "markdown"
    size: int = Field(gt=0)


ChunkerConfig = Annotated[
    FixedTokensConfig | SentenceConfig | RecursiveConfig | MarkdownConfig,
    Field(discriminator="kind"),
]


def chunker_name(
    config: FixedTokensConfig | SentenceConfig | RecursiveConfig | MarkdownConfig,
) -> str:
    """How the documents are split, in words a reader understands."""
    if isinstance(config, FixedTokensConfig):
        overlap = f", {config.overlap} overlap" if config.overlap else ""
        return f"Fixed size, {config.size} tokens{overlap}"
    if isinstance(config, SentenceConfig):
        overlap = (
            f", {config.overlap_sentences} sentence overlap" if config.overlap_sentences else ""
        )
        return f"Whole sentences, up to {config.max_tokens} tokens{overlap}"
    if isinstance(config, RecursiveConfig):
        return f"Paragraphs first, up to {config.size} tokens"
    return f"Markdown sections, up to {config.size} tokens"


def chunker_label(
    config: FixedTokensConfig | SentenceConfig | RecursiveConfig | MarkdownConfig,
) -> str:
    params = ", ".join(f"{k}={v}" for k, v in config.model_dump().items() if k != "kind")
    return f"{config.kind}({params})"


class RetrieverConfig(_Config):
    kind: Literal["dense", "bm25", "hybrid"]
    # Name from the embedding registry; required for dense and hybrid.
    embedder: str | None = None
    # BM25 analyzer. "auto" uses the most common language detected at ingest.
    language: str = "auto"
    fold_accents: bool = True
    stopwords: bool = True
    # Optional cross-encoder (a Hugging Face model id) applied to the top candidates.
    rerank: str | None = None
    rerank_max_tokens: int = Field(default=512, gt=8)

    @model_validator(mode="after")
    def _embedder_matches_kind(self) -> Self:
        from retrievalbench.embedding.registry import REGISTRY

        if self.kind == "bm25" and self.embedder is not None:
            raise ValueError("bm25 does not use an embedder; remove `embedder`")
        if self.kind != "bm25":
            if self.embedder is None:
                raise ValueError(f"{self.kind} retrieval needs `embedder`")
            if self.embedder not in REGISTRY:
                known = ", ".join(sorted(REGISTRY))
                raise ValueError(f"unknown embedder {self.embedder!r}; known: {known}")
        return self

    def label(self) -> str:
        name = self.kind if self.embedder is None else f"{self.kind}:{self.embedder}"
        return f"{name}+rerank" if self.rerank else name

    def name(self) -> str:
        """How it searches, in words a reader understands."""
        from retrievalbench.embedding.registry import REGISTRY

        model = REGISTRY[self.embedder].display if self.embedder else ""
        text = {
            "bm25": "Keyword search (BM25)",
            "dense": f"Meaning search ({model})",
            "hybrid": f"Hybrid: keyword + {model}",
        }[self.kind]
        return f"{text}, reranked" if self.rerank else text


class RunConfig(_Config):
    corpus: Path
    evalset: Path
    workdir: Path = Path(".retrievalbench")
    chunkers: list[ChunkerConfig] = Field(min_length=1)
    retrievers: list[RetrieverConfig] = Field(min_length=1)
    top_k: list[int] = Field(default_factory=lambda: [1, 3, 5, 10], min_length=1)
    seed: int = 13
    split: Literal["dev", "test", "all"] = "test"
    test_fraction: float = Field(default=0.5, gt=0.0, lt=1.0)
    min_overlap: float = Field(default=0.5, gt=0.0, le=1.0)
    bootstrap_resamples: int = Field(default=10_000, ge=100)
    max_length_policy: Literal["warn", "fail"] = "warn"
    allow_download: bool = False
    budget_usd: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _valid_k(self) -> Self:
        if any(k < 1 for k in self.top_k):
            raise ValueError("every top_k value must be at least 1")
        return self

    def resolved(self, base: Path) -> RunConfig:
        """Relative paths are relative to the config file, not the shell's folder."""

        def fix(p: Path) -> Path:
            return p if p.is_absolute() else (base / p).resolve()

        return self.model_copy(
            update={
                "corpus": fix(self.corpus),
                "evalset": fix(self.evalset),
                "workdir": fix(self.workdir),
            }
        )


class ConfigError(ValueError):
    """Bad configuration: exit code 1. The message names the file and line."""


def _line_of(node: Any, loc: tuple[int | str, ...]) -> int | None:
    import yaml

    for key in loc:
        if isinstance(node, yaml.MappingNode):
            match = next((v for k, v in node.value if k.value == key), None)
        elif isinstance(node, yaml.SequenceNode) and isinstance(key, int) and key < len(node.value):
            match = node.value[key]
        else:
            match = None
        if match is None:
            break
        node = match
    return int(node.start_mark.line) + 1 if node is not None else None


def load_config(path: Path) -> RunConfig:
    import yaml

    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc.strerror}") from None
    try:
        data = yaml.safe_load(text)
        root = yaml.compose(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f":{mark.line + 1}" if mark else ""
        raise ConfigError(
            f"{path}{where}: not valid YAML ({getattr(exc, 'problem', exc)})"
        ) from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping of settings at the top level")
    try:
        config = RunConfig.model_validate(data)
    except ValidationError as exc:
        lines = []
        for err in exc.errors():
            loc = tuple(p for p in err["loc"] if not (isinstance(p, str) and p in _KINDS))
            line = _line_of(root, loc)
            where = f"{path}:{line}" if line else str(path)
            field_path = ".".join(str(p) for p in loc) or "(top level)"
            lines.append(f"{where}: {field_path}: {err['msg']}")
        raise ConfigError("\n".join(lines)) from None
    return config.resolved(path.parent.resolve())


_KINDS = frozenset({"fixed_tokens", "sentence", "recursive", "markdown"})
