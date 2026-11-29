"""Per-format readers. Each returns decoded (not yet canonical) text."""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path

from retrievalbench.ingest.canonical import UnreadableFileError, decode_text_bytes

TEXT_SUFFIXES = frozenset({".txt", ".md", ".markdown"})
HTML_SUFFIXES = frozenset({".html", ".htm"})
PDF_SUFFIXES = frozenset({".pdf"})
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | HTML_SUFFIXES | PDF_SUFFIXES

# Under this many extracted characters per page, a PDF is probably scanned or
# laid out in a way the extractor cannot follow (C9).
MIN_PDF_CHARS_PER_PAGE = 200


class _HTMLText(HTMLParser):
    _SKIP = frozenset({"script", "style", "noscript", "template", "head"})
    _BLOCK = frozenset(
        {
            "p",
            "div",
            "section",
            "article",
            "li",
            "tr",
            "br",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "pre",
            "blockquote",
            "table",
            "ul",
            "ol",
            "header",
            "footer",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BLOCK:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in self._BLOCK:
            # Block boundaries become paragraph breaks so sentence and recursive
            # chunkers see the same structure a reader does.
            self._parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self._parts.append(data)

    def text(self) -> str:
        lines = (" ".join(line.split()) for line in "".join(self._parts).split("\n"))
        out: list[str] = []
        for line in lines:
            if line or (out and out[-1]):
                out.append(line)
        return "\n".join(out).strip()


def html_to_text(html: str) -> str:
    parser = _HTMLText()
    parser.feed(html)
    parser.close()
    return parser.text()


def read_pdf(path: Path) -> tuple[str, list[str]]:
    """Return text and warnings. PDF is optional because extraction quality varies."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise UnreadableFileError(
            "PDF support is not installed; run `uv sync --extra pdf` or convert to .txt"
        ) from exc
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n\n".join(p.strip() for p in pages if p.strip())
    warnings = pdf_quality_warnings(len(text), len(pages))
    return text, warnings


def pdf_quality_warnings(n_chars: int, n_pages: int) -> list[str]:
    if n_pages == 0:
        return ["PDF has no pages"]
    per_page = n_chars / n_pages
    if per_page < MIN_PDF_CHARS_PER_PAGE:
        return [
            f"only {per_page:.0f} characters per page were extracted; the PDF may be "
            "scanned or oddly laid out. Use a plain-text export for benchmarks."
        ]
    return []


def read_document(path: Path) -> tuple[str, list[str]]:
    """Read one file. Returns (text, warnings); raises UnreadableFileError to skip it."""
    suffix = path.suffix.lower()
    if suffix in PDF_SUFFIXES:
        return read_pdf(path)
    raw = path.read_bytes()
    text = decode_text_bytes(raw)
    if suffix in HTML_SUFFIXES:
        return html_to_text(text), []
    if suffix in TEXT_SUFFIXES:
        return text, []
    raise UnreadableFileError(f"unsupported file type {suffix or '(none)'}")
