"""Expand a run config into the pipelines to evaluate.

A pipeline is one chunker plus one retriever. Every k in `top_k` is scored from the
same ranking, so k is not part of the pipeline: retrieving once at max(k) and
cutting gives the same lists as retrieving separately for each k.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from retrievalbench.config import (
    FixedTokensConfig,
    MarkdownConfig,
    RecursiveConfig,
    RetrieverConfig,
    RunConfig,
    SentenceConfig,
    chunker_label,
)

AnyChunker = FixedTokensConfig | SentenceConfig | RecursiveConfig | MarkdownConfig


@dataclass(frozen=True)
class Pipeline:
    chunker: AnyChunker
    retriever: RetrieverConfig

    @property
    def pipeline_hash(self) -> str:
        joined = f"{self.chunker.config_hash()}:{self.retriever.config_hash()}"
        return hashlib.sha256(joined.encode()).hexdigest()[:16]

    @property
    def label(self) -> str:
        return f"{chunker_label(self.chunker)} | {self.retriever.label()}"

    def to_json(self) -> dict[str, object]:
        return {
            "chunker": self.chunker.model_dump(mode="json"),
            "retriever": self.retriever.model_dump(mode="json"),
        }


def expand_grid(config: RunConfig) -> list[Pipeline]:
    """Every chunker x retriever pair, deduplicated by hash, in config order."""
    seen: set[str] = set()
    pipelines = []
    for chunker in config.chunkers:
        for retriever in config.retrievers:
            pipeline = Pipeline(chunker, retriever)
            if pipeline.pipeline_hash not in seen:
                seen.add(pipeline.pipeline_hash)
                pipelines.append(pipeline)
    return pipelines
