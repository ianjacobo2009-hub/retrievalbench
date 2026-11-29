from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from retrievalbench.chunking.tokens import TiktokenCounter, default_counter
from retrievalbench.evalset import import_questions, save_questions
from retrievalbench.ingest import ingest_path
from tests.helpers import CONFIG, FIXTURES


@pytest.fixture(scope="session")
def counter() -> TiktokenCounter:
    return default_counter()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    shutil.copytree(FIXTURES / "corpus", tmp_path / "corpus")
    docs = ingest_path(tmp_path / "corpus").documents
    report = import_questions(FIXTURES / "questions.jsonl", docs)
    assert not report.unlocated, report.unlocated
    save_questions(tmp_path / "work" / "evalset.jsonl", report.imported)
    (tmp_path / "config.yaml").write_text(CONFIG, encoding="utf-8")
    return tmp_path
