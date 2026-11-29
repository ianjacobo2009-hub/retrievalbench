"""Build the demo corpus and evaluation set from the SQuAD v1.1 dev set.

Usage:
    curl -LO https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json
    uv run python examples/squad/make_demo.py dev-v1.1.json

Each selected Wikipedia article becomes one text file (paragraphs separated by a
blank line). Each SQuAD question becomes a Question whose gold spans are the
annotators' answer spans, mapped to offsets in the article's canonical text. The
different annotators' answers are copies of the same evidence (one evidence id),
so retrieving any of them counts.

SQuAD has no question types, so they are assigned by a simple rule (see
`question_type`). The rule is approximate and the README says so.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from retrievalbench.evalset import save_questions
from retrievalbench.ingest import canonicalize, ingest_path
from retrievalbench.models import GoldSpan, Origin, Question, QuestionType

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / "corpus"
EVALSET = HERE.parent / "evalset" / "squad-demo.jsonl"

# Sixteen mid-sized articles from different fields, so no single topic dominates.
ARTICLES = (
    "Normans",
    "Computational_complexity_theory",
    "Southern_California",
    "Sky_(United_Kingdom)",
    "Victoria_(Australia)",
    "Huguenot",
    "Steam_engine",
    "Oxygen",
    "1973_oil_crisis",
    "Amazon_rainforest",
    "Ctenophora",
    "Packet_switching",
    "Black_Death",
    "Geology",
    "Pharmacy",
    "Construction",
)

_NUMERIC_START = re.compile(
    r"^(how (many|much|long|old|far|large|big)|when|what (year|date))\b", re.I
)
_DEFINITION = re.compile(r"^(what|who) (is|are|was|were) (a |an |the )?[\w\s-]{1,40}\?$", re.I)
_NEGATION = re.compile(r"\b(not|n't|never|no longer|without)\b", re.I)


def question_type(question: str, answers: list[str]) -> QuestionType:
    if _NEGATION.search(question):
        return QuestionType.NEGATION
    if _NUMERIC_START.search(question) or all(re.search(r"\d", a) for a in answers):
        return QuestionType.NUMERIC
    if _DEFINITION.match(question.strip()):
        return QuestionType.DEFINITION
    return QuestionType.FACTOID


def build(squad_path: Path) -> None:
    data = {a["title"]: a for a in json.loads(squad_path.read_text(encoding="utf-8"))["data"]}
    CORPUS.mkdir(parents=True, exist_ok=True)
    pending: list[tuple[str, dict[str, object], list[tuple[int, int, str]]]] = []
    skipped = 0
    for title in ARTICLES:
        parts: list[str] = []
        offset = 0
        for paragraph in data[title]["paragraphs"]:
            raw = paragraph["context"]
            context = canonicalize(raw)
            for qa in paragraph["qas"]:
                spans = []
                for answer in qa["answers"]:
                    start = len(canonicalize(raw[: answer["answer_start"]]))
                    text = canonicalize(answer["text"])
                    if context[start : start + len(text)] != text:
                        continue
                    spans.append((offset + start, offset + start + len(text), text))
                if spans:
                    pending.append((f"{title}.txt", qa, spans))
                else:
                    skipped += 1
            parts.append(context)
            offset += len(context) + 2  # the "\n\n" separator
        (CORPUS / f"{title}.txt").write_text("\n\n".join(parts), encoding="utf-8")

    docs = {d.source_path: d for d in ingest_path(CORPUS).documents}
    questions = []
    for source, qa, spans in pending:
        doc = docs[source]
        unique = sorted({(s, e) for s, e, _ in spans})
        for s, e, text in spans:
            assert doc.text[s:e] == text, (source, qa["id"])
        questions.append(
            Question(
                question_id=str(qa["id"]),
                text=str(qa["question"]).strip(),
                gold_spans=tuple(GoldSpan(doc_id=doc.doc_id, start=s, end=e) for s, e in unique),
                question_type=question_type(str(qa["question"]), [t for _, _, t in spans]),
                origin=Origin.IMPORTED,
                validated=True,
            )
        )
    save_questions(EVALSET, questions)
    print(f"{len(docs)} documents, {len(questions)} questions, {skipped} skipped")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
