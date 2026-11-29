"""Read and write evaluation sets, and import hand-written questions."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from retrievalbench.evalset.locate import locate_quote
from retrievalbench.models import Document, GoldSpan, Origin, Question, QuestionType
from retrievalbench.store.db import atomic_write_text


def save_questions(path: Path, questions: Iterable[Question]) -> None:
    lines = [q.model_dump_json() for q in questions]
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))


def load_questions(path: Path) -> list[Question]:
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                questions.append(Question.model_validate_json(line))
            except ValidationError as exc:
                raise ValueError(f"{path}:{number}: invalid question: {exc}") from exc
    return questions


def evalset_hash(questions: Iterable[Question]) -> str:
    canonical = "\n".join(sorted(q.model_dump_json() for q in questions))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass
class ImportReport:
    imported: list[Question] = field(default_factory=list)
    unlocated: list[str] = field(default_factory=list)  # "line N: reason"


def _rows(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for number, row in enumerate(csv.DictReader(handle), start=2):
                yield number, dict(row)
        return
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            yield number, json.loads(line)


def import_questions(path: Path, documents: list[Document]) -> ImportReport:
    """Import rows of {question, doc, answer_quote[, question_type, evidence]}.

    `doc` is a document's source path (as ingest reports it) or its doc_id. The
    quote is located in that document; every occurrence becomes a gold span with the
    same evidence id, because each copy is an equally correct answer (E2). Several
    rows with the same question text are merged into one multi-evidence question.
    """
    by_path = {d.source_path: d for d in documents}
    by_id = {d.doc_id: d for d in documents}
    report = ImportReport()
    merged: dict[str, dict[str, Any]] = {}
    for number, row in _rows(path):
        text = str(row.get("question", "")).strip()
        doc_ref = str(row.get("doc", "")).strip()
        quote = str(row.get("answer_quote", ""))
        doc = by_path.get(doc_ref) or by_id.get(doc_ref)
        if not text or doc is None:
            report.unlocated.append(
                f"line {number}: unknown document {doc_ref!r} or empty question"
            )
            continue
        spans = locate_quote(doc.text, quote)
        if not spans:
            report.unlocated.append(f"line {number}: quote not found in {doc_ref}")
            continue
        entry = merged.setdefault(
            text, {"type": row.get("question_type") or "factoid", "spans": [], "next_evidence": 0}
        )
        raw_evidence = row.get("evidence")
        # An explicit 0 is a valid id, so test for absence rather than falsiness.
        evidence = entry["next_evidence"] if raw_evidence in (None, "") else int(raw_evidence)
        entry["next_evidence"] = max(entry["next_evidence"], evidence + 1)
        for s, e in spans:
            span = GoldSpan(doc_id=doc.doc_id, start=s, end=e, evidence=evidence)
            if span not in entry["spans"]:
                entry["spans"].append(span)
    for text, entry in merged.items():
        report.imported.append(
            Question(
                question_id=hashlib.sha256(text.encode("utf-8")).hexdigest()[:12],
                text=text,
                gold_spans=tuple(entry["spans"]),
                question_type=QuestionType(entry["type"]),
                origin=Origin.IMPORTED,
                validated=True,
            )
        )
    return report
