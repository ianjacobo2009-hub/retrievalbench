"""Core records shared by every pipeline stage.

All offsets are Unicode code-point offsets into a document's canonical text
(NFC, LF line endings, no BOM), which is produced once at ingest. Nothing
downstream re-normalizes, so an offset computed anywhere means the same thing
everywhere.
"""

from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def short_hash(*parts: str) -> str:
    """Stable 16-hex-digit id. 64 bits is plenty for corpus-sized collections."""
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return digest[:16]


class Document(_Frozen):
    doc_id: str
    source_path: str
    text: str
    language: str = "unknown"
    metadata: dict[str, str] = Field(default_factory=dict)

    @classmethod
    def from_canonical_text(
        cls,
        text: str,
        source_path: str,
        language: str = "unknown",
        metadata: dict[str, str] | None = None,
    ) -> Document:
        # The id depends on content only, so renaming or moving a file keeps its labels valid.
        return cls(
            doc_id=short_hash(text),
            source_path=source_path,
            text=text,
            language=language,
            metadata=metadata or {},
        )


class Chunk(_Frozen):
    chunk_id: str
    doc_id: str
    start: int = Field(ge=0)
    end: int
    text: str
    token_count: int = Field(ge=0)
    metadata: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _span_matches_text(self) -> Self:
        if self.end <= self.start:
            raise ValueError(f"chunk end ({self.end}) must be greater than start ({self.start})")
        if len(self.text) != self.end - self.start:
            raise ValueError("chunk text length does not match its offsets")
        return self


class GoldSpan(_Frozen):
    doc_id: str
    start: int = Field(ge=0)
    end: int
    # Spans that share an evidence id are interchangeable copies of the same evidence
    # (the same passage in two places, E2): finding any one of them is enough. A
    # question that needs two separate pieces of evidence uses two evidence ids, and
    # recall counts evidence ids covered, not spans.
    evidence: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _non_empty(self) -> Self:
        if self.end <= self.start:
            raise ValueError(
                f"gold span end ({self.end}) must be greater than start ({self.start})"
            )
        return self


class QuestionType(StrEnum):
    FACTOID = "factoid"
    DEFINITION = "definition"
    MULTI_SENTENCE = "multi-sentence"
    NUMERIC = "numeric"
    NEGATION = "negation"


class Split(StrEnum):
    DEV = "dev"
    TEST = "test"


class Origin(StrEnum):
    SYNTHETIC = "synthetic"
    MANUAL = "manual"
    IMPORTED = "imported"


class Question(_Frozen):
    question_id: str
    text: str
    # Several spans are allowed: copies of the same evidence in different places (E2)
    # and separate pieces of evidence for multi-span questions. See GoldSpan.evidence.
    gold_spans: tuple[GoldSpan, ...] = Field(min_length=1)
    question_type: QuestionType = QuestionType.FACTOID
    split: Split = Split.TEST
    origin: Origin = Origin.MANUAL
    validated: bool = False
    # Share of the question's content words that also appear in its gold evidence.
    # High values mean the question copies the passage, which flatters BM25 (E3).
    lexical_overlap: float | None = Field(default=None, ge=0.0, le=1.0)

    @property
    def evidence_count(self) -> int:
        return len({span.evidence for span in self.gold_spans})


class RankedChunk(_Frozen):
    """One entry of a retriever's ranked output. Rank is 1-based."""

    rank: int = Field(ge=1)
    chunk_id: str
    doc_id: str
    start: int = Field(ge=0)
    end: int
    score: float
