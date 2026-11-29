"""Terminal review of synthetic questions (E4).

Shows a random sample with the gold span highlighted in its surrounding text; the
reviewer accepts, rejects, edits or skips each one. Accepted and edited questions
are marked validated; rejected ones are removed. The rejection share of the sample
is an estimate of how many bad questions remain in the unreviewed rest.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

from retrievalbench.models import Document, Origin, Question

CONTEXT_CHARS = 300

Ask = Callable[[str], str]
Show = Callable[[str], None]


@dataclass
class ReviewResult:
    questions: list[Question]
    accepted: int = 0
    rejected: int = 0
    edited: int = 0
    skipped: int = 0


def render(question: Question, docs: dict[str, Document]) -> str:
    span = question.gold_spans[0]
    text = docs[span.doc_id].text
    before = text[max(0, span.start - CONTEXT_CHARS) : span.start]
    after = text[span.end : span.end + CONTEXT_CHARS]
    overlap = (
        "" if question.lexical_overlap is None else f"  overlap {question.lexical_overlap:.2f}"
    )
    return (
        f"[bold]{question.text}[/]  ({question.question_type.value}{overlap})\n"
        f"...{before}[reverse]{text[span.start : span.end]}[/reverse]{after}..."
    )


def review(
    questions: list[Question],
    documents: list[Document],
    sample: int,
    seed: int,
    ask: Ask = input,
    show: Show = print,
) -> ReviewResult:
    docs = {d.doc_id: d for d in documents}
    pending = [
        i for i, q in enumerate(questions) if q.origin == Origin.SYNTHETIC and not q.validated
    ]
    chosen = sorted(random.Random(seed).sample(pending, min(sample, len(pending))))
    result = ReviewResult(questions=list(questions))
    removed: set[int] = set()
    for number, index in enumerate(chosen, start=1):
        question = questions[index]
        show(f"\n{number}/{len(chosen)}\n{render(question, docs)}")
        answer = ask("[a]ccept  [r]eject  [e]dit  [s]kip  [q]uit > ").strip().lower()
        if answer.startswith("q"):
            break
        if answer.startswith("a"):
            result.questions[index] = question.model_copy(update={"validated": True})
            result.accepted += 1
        elif answer.startswith("r"):
            removed.add(index)
            result.rejected += 1
        elif answer.startswith("e"):
            new_text = ask("new question text > ").strip()
            if new_text:
                result.questions[index] = question.model_copy(
                    update={"text": new_text, "validated": True}
                )
                result.edited += 1
            else:
                result.skipped += 1
        else:
            result.skipped += 1
    result.questions = [q for i, q in enumerate(result.questions) if i not in removed]
    return result
