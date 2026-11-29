"""Metric values checked against arithmetic done by hand (shown in comments)."""

from __future__ import annotations

import math

import pytest

from retrievalbench.metrics.matching import chunk_matches_span, match_ranking
from retrievalbench.metrics.ranking import score_question
from retrievalbench.models import Question
from tests.helpers import gold, ranked

E0 = frozenset({0})
E1 = frozenset({1})
NONE: frozenset[int] = frozenset()


def test_single_evidence_found_at_rank_3() -> None:
    s = score_question([NONE, NONE, E0, NONE, NONE], n_evidence=1, k=5)
    assert s.hit == 1.0
    assert s.recall == 1.0  # 1 of 1 piece of evidence
    assert s.precision == pytest.approx(0.2)  # 1 credited position / k=5
    assert s.mrr == pytest.approx(1 / 3)
    # DCG = 1/log2(3+1) = 0.5 ; ideal = 1/log2(2) = 1 ; nDCG = 0.5
    assert s.ndcg == pytest.approx(0.5)
    assert s.first_hit_rank == 3


def test_two_evidence_one_found() -> None:
    s = score_question([E1, NONE, NONE], n_evidence=2, k=3)
    assert s.recall == pytest.approx(0.5)  # 1 of 2
    assert s.precision == pytest.approx(1 / 3)
    assert s.mrr == 1.0
    # DCG = 1/log2(2) = 1 ; ideal = 1 + 1/log2(3) = 1.6309 ; nDCG = 0.6131
    assert s.ndcg == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_two_evidence_found_at_ranks_1_and_2_is_perfect() -> None:
    s = score_question([E0, E1, NONE], n_evidence=2, k=3)
    assert s.recall == 1.0
    assert s.ndcg == pytest.approx(1.0)
    assert s.precision == pytest.approx(2 / 3)


def test_miss_scores_zero_everywhere() -> None:
    s = score_question([NONE, NONE], n_evidence=1, k=2)
    assert (s.hit, s.recall, s.precision, s.mrr, s.ndcg) == (0.0, 0.0, 0.0, 0.0, 0.0)
    assert s.first_hit_rank is None


def test_E7_short_result_list_is_not_padded_or_overrun() -> None:
    # Only 2 results came back for k=10; the hit at rank 2 still counts and
    # precision divides by k: 1 / 10 = 0.1.
    s = score_question([NONE, E0], n_evidence=1, k=10)
    assert s.mrr == pytest.approx(0.5)
    assert s.precision == pytest.approx(0.1)
    empty = score_question([], n_evidence=1, k=5)
    assert empty.hit == 0.0
    assert empty.ndcg == 0.0


def test_E7_match_ranking_never_returns_more_than_retrieved() -> None:
    r = ranked("d", [(0, 10)])
    assert len(match_ranking(r, [gold("d", 0, 10)], k=5, min_overlap=0.5)) == 1


def test_E8_zero_relevant_items_defined_without_division() -> None:
    from retrievalbench.metrics.ranking import ndcg

    assert ndcg({}, n_evidence=0, k=5) == 0.0
    with pytest.raises(ValueError, match="at least one"):
        score_question([NONE], n_evidence=0, k=1)
    with pytest.raises(ValueError, match="k must be"):
        score_question([NONE], n_evidence=1, k=0)


def test_E9_overlapping_chunks_on_one_span_credit_once() -> None:
    # Three chunks all contain the same answer. Without dedup precision would be 3/3.
    s = score_question([E0, E0, E0], n_evidence=1, k=3)
    assert s.precision == pytest.approx(1 / 3)
    assert s.credited_positions == 1
    assert s.mrr == 1.0  # MRR uses the first hit only


def test_one_chunk_covering_two_pieces_of_evidence_is_capped_at_one() -> None:
    # DCG = 1 + 1 (both first covered at rank 1) = 2 ; ideal = 1.6309 ; capped to 1.
    s = score_question([frozenset({0, 1})], n_evidence=2, k=3)
    assert s.ndcg == 1.0
    assert s.recall == 1.0


@pytest.mark.parametrize(
    ("chunk", "expected"),
    [
        ((0, 100), True),  # chunk contains the whole 40-char gold span
        ((30, 60), True),  # 30 of 40 gold chars = 75%
        ((45, 200), False),  # 15 of 40 gold chars, 15 of 155 chunk chars
        ((25, 35), True),  # tiny chunk fully inside gold: 100% of chunk
        ((60, 90), False),  # no overlap
    ],
)
def test_overlap_rule_either_direction(chunk: tuple[int, int], expected: bool) -> None:
    g = gold("d", 20, 60)
    assert chunk_matches_span("d", chunk[0], chunk[1], g, 0.5) is expected


def test_overlap_requires_same_document() -> None:
    assert not chunk_matches_span("other", 20, 60, gold("d", 20, 60), 0.5)


def test_E2_any_copy_of_duplicated_evidence_is_a_full_hit() -> None:
    # The answer paragraph appears in doc a and doc b; retrieving b's copy is a hit
    # and full recall, because both spans share evidence id 0.
    q = Question(
        question_id="q",
        text="?",
        gold_spans=(gold("a", 0, 50), gold("b", 100, 150)),
    )
    r = ranked("b", [(100, 150)])
    matches = match_ranking(r, q.gold_spans, k=1, min_overlap=0.5)
    s = score_question(matches, q.evidence_count, k=1)
    assert (s.hit, s.recall) == (1.0, 1.0)


def test_rank_order_comes_from_rank_field_not_list_order() -> None:
    r = list(reversed(ranked("d", [(0, 10), (50, 60)])))
    matches = match_ranking(r, [gold("d", 50, 60)], k=2, min_overlap=0.5)
    assert matches == [NONE, E0]
