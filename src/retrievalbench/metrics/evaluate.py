"""Score one question's ranked list and keep everything needed to trace the number back."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from retrievalbench.metrics.matching import match_ranking
from retrievalbench.metrics.ranking import QuestionScores, score_question
from retrievalbench.models import Question, RankedChunk


@dataclass(frozen=True)
class QuestionResult:
    question_id: str
    question_type: str
    doc_ids: tuple[str, ...]
    k: int
    scores: QuestionScores
    # Which evidence each returned position matched, so a report can show hits and
    # misses per rank for any question.
    matches: tuple[frozenset[int], ...]


def evaluate_question(
    question: Question,
    ranked: Sequence[RankedChunk],
    k: int,
    min_overlap: float = 0.5,
) -> QuestionResult:
    matches = match_ranking(ranked, question.gold_spans, k, min_overlap)
    return QuestionResult(
        question_id=question.question_id,
        question_type=question.question_type.value,
        doc_ids=tuple(sorted({s.doc_id for s in question.gold_spans})),
        k=k,
        scores=score_question(matches, question.evidence_count, k),
        matches=tuple(matches),
    )
