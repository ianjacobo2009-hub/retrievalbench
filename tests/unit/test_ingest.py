from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from retrievalbench.ingest import UnreadableFileError, canonicalize, ingest_path
from retrievalbench.ingest.canonical import decode_text_bytes
from retrievalbench.ingest.language import detect_language
from retrievalbench.ingest.loaders import html_to_text, pdf_quality_warnings, read_document

LONG_PARA = (
    "This paragraph appears in two different files because it was copied from a shared "
    "policy template, which happens all the time in real document collections."
)


def test_C7_canonical_text_is_nfc_with_lf_line_endings() -> None:
    nfd = unicodedata.normalize("NFD", "Canción\r\nniño\rfin")
    assert canonicalize(nfd) == "Canción\nniño\nfin"
    assert unicodedata.is_normalized("NFC", canonicalize(nfd))


def test_C7_bom_is_removed() -> None:
    assert decode_text_bytes("﻿hola".encode()) == "hola"


def test_C7_nfc_and_nfd_files_give_the_same_document(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text(unicodedata.normalize("NFD", "Acción rápida"), encoding="utf-8")
    (tmp_path / "b.txt").write_text(unicodedata.normalize("NFC", "Acción rápida"), encoding="utf-8")
    result = ingest_path(tmp_path)
    assert len(result.documents) == 1
    assert len(result.duplicate_documents) == 1


def test_C4_offsets_found_in_canonical_text_stay_valid(tmp_path: Path) -> None:
    raw = "Línea uno\r\nEl café 🚀 está listo.\r\n"
    (tmp_path / "x.txt").write_bytes(raw.encode("utf-8-sig"))
    doc = ingest_path(tmp_path).documents[0]
    quote = canonicalize("café 🚀 está")
    start = doc.text.index(quote)
    assert doc.text[start : start + len(quote)] == quote
    assert "\r" not in doc.text


def test_binary_empty_and_undecodable_files_are_skipped_with_reasons(tmp_path: Path) -> None:
    (tmp_path / "bin.txt").write_bytes(b"abc\x00\x01\x02")
    (tmp_path / "empty.txt").write_text("   \n\n ", encoding="utf-8")
    (tmp_path / "latin1.txt").write_bytes("canción".encode("latin-1"))
    (tmp_path / "ok.txt").write_text("fine", encoding="utf-8")
    result = ingest_path(tmp_path)
    reasons = {s.path: s.reason for s in result.skipped}
    assert "binary" in reasons["bin.txt"]
    assert "empty" in reasons["empty.txt"]
    assert "UTF-8" in reasons["latin1.txt"]
    assert [d.source_path for d in result.documents] == ["ok.txt"]


def test_C8_duplicate_documents_are_counted_once(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("same content", encoding="utf-8")
    (tmp_path / "b.txt").write_text("same content", encoding="utf-8")
    result = ingest_path(tmp_path)
    assert len(result.documents) == 1
    assert result.duplicate_documents[0].duplicate_of == "a.txt"


def test_E2_duplicate_passages_across_documents_are_reported(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text(f"Intro A.\n\n{LONG_PARA}\n", encoding="utf-8")
    # Re-wrapped and with different case: still the same passage.
    (tmp_path / "b.txt").write_text(
        f"Intro B.\n\n{LONG_PARA.upper().replace(' ', chr(10), 3)}", encoding="utf-8"
    )
    result = ingest_path(tmp_path)
    assert len(result.duplicate_passages) == 1
    dup = result.duplicate_passages[0]
    assert len(dup.locations) == 2
    for loc in dup.locations:
        doc = next(d for d in result.documents if d.doc_id == loc.doc_id)
        assert doc.text[loc.start : loc.end].casefold().split() == LONG_PARA.casefold().split()


def test_O6_unusual_paths_spaces_and_non_ascii(tmp_path: Path) -> None:
    folder = tmp_path / "carpeta con espacios" / "año 2026 📁"
    folder.mkdir(parents=True)
    (folder / "información útil.md").write_text("# Título\n\nTexto.", encoding="utf-8")
    result = ingest_path(tmp_path)
    assert result.documents[0].source_path == "carpeta con espacios/año 2026 📁/información útil.md"


def test_hidden_and_unsupported_files_are_ignored(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "notes.txt").write_text("ignore me", encoding="utf-8")
    (tmp_path / "data.csv").write_text("a,b", encoding="utf-8")
    (tmp_path / "keep.txt").write_text("keep", encoding="utf-8")
    assert [d.source_path for d in ingest_path(tmp_path).documents] == ["keep.txt"]


def test_single_file_path(tmp_path: Path) -> None:
    f = tmp_path / "one.txt"
    f.write_text("just one", encoding="utf-8")
    assert ingest_path(f).documents[0].source_path == "one.txt"


def test_unsupported_suffix_raises(tmp_path: Path) -> None:
    f = tmp_path / "x.docx"
    f.write_bytes(b"PK")
    with pytest.raises(UnreadableFileError, match="unsupported"):
        read_document(f)


def test_html_text_extraction_keeps_blocks_and_drops_scripts() -> None:
    html = (
        "<html><head><title>t</title></head><body><script>var x=1;</script>"
        "<h1>Title</h1><p>First &amp; second.</p><p>Third   para</p></body></html>"
    )
    assert html_to_text(html) == "Title\n\nFirst & second.\n\nThird para"


def test_C9_pdf_with_little_text_per_page_warns() -> None:
    assert pdf_quality_warnings(n_chars=150, n_pages=3)
    assert pdf_quality_warnings(n_chars=0, n_pages=0) == ["PDF has no pages"]
    assert pdf_quality_warnings(n_chars=6000, n_pages=3) == []


def test_C9_pdf_without_optional_dependency_is_skipped_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    # A None entry in sys.modules makes `import pypdf` raise ImportError.
    monkeypatch.setitem(sys.modules, "pypdf", None)
    (tmp_path / "scan.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "ok.txt").write_text("fine", encoding="utf-8")
    result = ingest_path(tmp_path)
    assert "uv sync --extra pdf" in result.skipped[0].reason
    assert len(result.documents) == 1


def test_language_detection_en_es_unknown() -> None:
    en = "The model was trained on the data and it is used for the retrieval of the documents."
    es = "El modelo fue entrenado con los datos y se usa para la recuperación de los documentos."
    assert detect_language(en) == "en"
    assert detect_language(es) == "es"
    assert detect_language("x y z 123") == "unknown"


def test_language_override(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("short", encoding="utf-8")
    assert ingest_path(tmp_path, language="es").documents[0].language == "es"
