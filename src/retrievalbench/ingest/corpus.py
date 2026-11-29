"""Ingest a folder of documents into canonical Documents plus a report of what was skipped."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from retrievalbench.ingest.canonical import UnreadableFileError, canonicalize
from retrievalbench.ingest.language import detect_language
from retrievalbench.ingest.loaders import SUPPORTED_SUFFIXES, read_document
from retrievalbench.models import Document, GoldSpan
from retrievalbench.textspans import paragraph_spans

# Paragraphs shorter than this repeat for boring reasons (headers, "See also").
MIN_DUPLICATE_PASSAGE_CHARS = 80


@dataclass(frozen=True)
class SkippedFile:
    path: str
    reason: str


@dataclass(frozen=True)
class DuplicateDocument:
    path: str
    duplicate_of: str


@dataclass(frozen=True)
class DuplicatePassage:
    """The same paragraph at several locations. A question about it has several valid
    answers, so its gold labels should list every location (E2)."""

    text_preview: str
    locations: tuple[GoldSpan, ...]


@dataclass
class IngestResult:
    documents: list[Document] = field(default_factory=list)
    skipped: list[SkippedFile] = field(default_factory=list)
    duplicate_documents: list[DuplicateDocument] = field(default_factory=list)
    duplicate_passages: list[DuplicatePassage] = field(default_factory=list)
    warnings: dict[str, list[str]] = field(default_factory=dict)


def iter_source_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    # Sorted so document order, and therefore everything seeded downstream, is stable.
    return sorted(
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_SUFFIXES
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )


def ingest_path(root: Path, language: str = "auto") -> IngestResult:
    result = IngestResult()
    seen: dict[str, str] = {}
    for path in iter_source_files(root):
        rel = path.relative_to(root).as_posix() if root.is_dir() else path.name
        try:
            raw_text, warnings = read_document(path)
        except UnreadableFileError as exc:
            result.skipped.append(SkippedFile(rel, str(exc)))
            continue
        except OSError as exc:
            result.skipped.append(SkippedFile(rel, f"could not read file: {exc.strerror}"))
            continue

        text = canonicalize(raw_text)
        if not text.strip():
            result.skipped.append(SkippedFile(rel, "empty or whitespace only"))
            continue

        lang = detect_language(text) if language == "auto" else language
        doc = Document.from_canonical_text(text, source_path=rel, language=lang)
        if doc.doc_id in seen:  # C8: identical content counted once
            result.duplicate_documents.append(DuplicateDocument(rel, seen[doc.doc_id]))
            continue
        seen[doc.doc_id] = rel
        if warnings:
            result.warnings[rel] = warnings
        result.documents.append(doc)

    result.duplicate_passages = find_duplicate_passages(result.documents)
    return result


def find_duplicate_passages(documents: list[Document]) -> list[DuplicatePassage]:
    by_hash: dict[str, list[GoldSpan]] = defaultdict(list)
    previews: dict[str, str] = {}
    for doc in documents:
        for start, end in paragraph_spans(doc.text):
            if end - start < MIN_DUPLICATE_PASSAGE_CHARS:
                continue
            # Whitespace-insensitive and case-insensitive: re-wrapped copies still count.
            key_text = " ".join(doc.text[start:end].split()).casefold()
            key = hashlib.sha256(key_text.encode("utf-8")).hexdigest()
            by_hash[key].append(GoldSpan(doc_id=doc.doc_id, start=start, end=end))
            previews.setdefault(key, doc.text[start:end][:80])
    return [
        DuplicatePassage(previews[key], tuple(spans))
        for key, spans in by_hash.items()
        if len(spans) > 1
    ]
