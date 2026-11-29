"""Split Markdown into heading sections made of atomic blocks.

Blocks are the things a reader treats as one unit: a fenced code block, a table,
a list, a paragraph. Keeping them whole matters because half a table or half a
function is rarely enough evidence to answer a question (C5).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

Span = tuple[int, int]

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t#]*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_TABLE_ROW = re.compile(r"^ {0,3}\|")
_LIST_ITEM = re.compile(r"^ {0,3}(?:[-*+]|\d{1,9}[.)])[ \t]+")


@dataclass
class Section:
    heading_path: tuple[str, ...]
    blocks: list[Span] = field(default_factory=list)


def _lines(text: str) -> list[tuple[int, int]]:
    """(start, end) of each line, end excluding the newline."""
    out = []
    pos = 0
    for line in text.split("\n"):
        out.append((pos, pos + len(line)))
        pos += len(line) + 1
    return out


def _block_kind(line: str) -> str:
    if not line.strip():
        return "blank"
    if _FENCE.match(line):
        return "fence"
    if _TABLE_ROW.match(line):
        return "table"
    if _LIST_ITEM.match(line):
        return "list"
    return "paragraph"


def markdown_sections(text: str) -> list[Section]:
    lines = _lines(text)
    path: list[tuple[int, str]] = []  # (level, title) stack
    sections = [Section(heading_path=())]
    i = 0
    while i < len(lines):
        s, e = lines[i]
        line = text[s:e]
        heading = _HEADING.match(line)
        if heading:
            level = len(heading.group(1))
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, heading.group(2).strip()))
            # The heading line opens the new section so its words are retrievable
            # together with the content under it.
            sections.append(Section(tuple(t for _, t in path), [(s, e)]))
            i += 1
            continue
        kind = _block_kind(line)
        if kind == "blank":
            i += 1
            continue
        j = _block_end(text, lines, i, kind)
        sections[-1].blocks.append((s, lines[j][1]))
        i = j + 1
    return [sec for sec in sections if sec.blocks]


def _block_end(text: str, lines: list[tuple[int, int]], i: int, kind: str) -> int:
    """Index of the last line belonging to the block that starts at line i."""
    if kind == "fence":
        fence = _FENCE.match(text[lines[i][0] : lines[i][1]])
        marker = fence.group(1) if fence else "```"
        for j in range(i + 1, len(lines)):
            if text[lines[j][0] : lines[j][1]].lstrip().startswith(marker):
                return j
        return len(lines) - 1  # unclosed fence runs to the end, as in CommonMark
    j = i
    while j + 1 < len(lines):
        nxt = text[lines[j + 1][0] : lines[j + 1][1]]
        nxt_kind = _block_kind(nxt)
        if _HEADING.match(nxt) or nxt_kind in ("blank", "fence"):
            break
        if kind == "table" and nxt_kind != "table":
            break
        if kind == "list" and nxt_kind not in ("list", "paragraph"):
            break
        if kind == "paragraph" and nxt_kind in ("table", "list"):
            break
        j += 1
    return j
