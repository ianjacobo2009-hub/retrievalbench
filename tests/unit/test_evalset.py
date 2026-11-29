from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest

from retrievalbench.evalset import (
    assign_splits,
    document_split,
    evalset_hash,
    import_questions,
    load_questions,
    locate_quote,
    save_questions,
)
from retrievalbench.models import Question, Split
from tests.helpers import gold, make_doc

TEXT = (
    "Tides are caused mainly by the Moon. The Sun also contributes.\n\n"
    "Spring tides have the largest range.\n\nTides are caused mainly by the Moon."
)


def test_locate_exact_finds_every_occurrence() -> None:
    spans = locate_quote(TEXT, "Tides are caused mainly by the Moon.")
    assert len(spans) == 2
    for s, e in spans:
        assert TEXT[s:e] == "Tides are caused mainly by the Moon."


def test_locate_tolerates_whitespace_case_and_curly_quotes() -> None:
    text = "He said “the  Moon\nmatters” here."
    ((s, e),) = locate_quote(text, 'the moon matters"')
    assert text[s:e] == "the  Moon\nmatters”"


def test_locate_nfd_quote_in_nfc_text() -> None:
    text = "La fotosíntesis ocurre en los cloroplastos."
    quote = unicodedata.normalize("NFD", "fotosíntesis ocurre")
    ((s, e),) = locate_quote(text, quote)
    assert text[s:e] == "fotosíntesis ocurre"


def test_locate_fuzzy_fallback_and_miss() -> None:
    ((s, e),) = locate_quote(TEXT, "Spring tides have the largest ranges")  # one letter off
    assert TEXT[s:e].startswith("Spring tides have the largest range")
    assert locate_quote(TEXT, "Coffee grows in the bean belt") == []
    assert locate_quote(TEXT, "   ") == []


def test_E5_split_is_by_document_and_seeded() -> None:
    assert document_split("doc-a", seed=1) == document_split("doc-a", seed=1)
    ids = [f"doc{i}" for i in range(200)]
    test_share = sum(document_split(d, seed=7) == Split.TEST for d in ids) / len(ids)
    assert 0.4 < test_share < 0.6
    assert [document_split(d, 7) for d in ids] != [document_split(d, 8) for d in ids]


def test_E5_questions_on_one_document_share_a_split() -> None:
    qs = [
        Question(question_id=f"q{i}", text="?", gold_spans=(gold("same-doc", 0, 5),))
        for i in range(10)
    ]
    assert len({q.split for q in assign_splits(qs, seed=3)}) == 1


def test_E5_question_spanning_dev_and_test_documents_goes_to_dev() -> None:
    dev_doc = next(f"d{i}" for i in range(100) if document_split(f"d{i}", 0) == Split.DEV)
    test_doc = next(f"d{i}" for i in range(100) if document_split(f"d{i}", 0) == Split.TEST)
    q = Question(
        question_id="q",
        text="?",
        gold_spans=(gold(dev_doc, 0, 5), gold(test_doc, 0, 5, evidence=1)),
    )
    assert assign_splits([q], seed=0)[0].split == Split.DEV


def test_import_jsonl_locates_quotes_and_marks_copies_as_one_evidence(tmp_path: Path) -> None:
    doc = make_doc(TEXT, "tides.txt")
    rows = [
        {
            "question": "What causes tides?",
            "doc": "tides.txt",
            "answer_quote": "Tides are caused mainly by the Moon.",
            "evidence": 0,
        },
        {"question": "Missing", "doc": "tides.txt", "answer_quote": "not in the text at all"},
        {"question": "Wrong doc", "doc": "nope.txt", "answer_quote": "x"},
    ]
    f = tmp_path / "q.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    report = import_questions(f, [doc])
    assert len(report.imported) == 1
    q = report.imported[0]
    assert len(q.gold_spans) == 2  # both copies of the sentence (E2)
    assert q.evidence_count == 1
    assert len(report.unlocated) == 2


def test_import_rows_with_same_question_become_multi_evidence(tmp_path: Path) -> None:
    doc = make_doc(TEXT, "tides.txt")
    f = tmp_path / "q.csv"
    f.write_text(
        "question,doc,answer_quote,question_type\n"
        "Tell me about tides,tides.txt,The Sun also contributes.,multi-sentence\n"
        "Tell me about tides,tides.txt,Spring tides have the largest range.,multi-sentence\n",
        encoding="utf-8",
    )
    (q,) = import_questions(f, [doc]).imported
    assert q.evidence_count == 2
    assert q.question_type.value == "multi-sentence"


def test_import_accepts_doc_id_and_deduplicates_spans(tmp_path: Path) -> None:
    doc = make_doc(TEXT, "tides.txt")
    row = {"question": "Range?", "doc": doc.doc_id, "answer_quote": "largest range", "evidence": 0}
    f = tmp_path / "q.jsonl"
    f.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    (q,) = import_questions(f, [doc]).imported
    assert len(q.gold_spans) == 1


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    qs = [Question(question_id="q1", text="¿Qué?", gold_spans=(gold("d", 0, 4),))]
    path = tmp_path / "set.jsonl"
    save_questions(path, qs)
    assert load_questions(path) == qs
    assert evalset_hash(qs) == evalset_hash(list(reversed(qs)))


def test_load_reports_the_bad_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"question_id": "q", "text": "x", "gold_spans": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:1"):
        load_questions(path)
