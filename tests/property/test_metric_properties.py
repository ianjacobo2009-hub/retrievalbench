"""Metric invariants over random rankings."""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from retrievalbench.metrics.ranking import score_question

N_EVIDENCE = st.integers(1, 4)


@st.composite
def rankings(draw: st.DrawFn) -> tuple[list[frozenset[int]], int, int]:
    n_evidence = draw(N_EVIDENCE)
    k = draw(st.integers(1, 12))
    length = draw(st.integers(0, k))  # E7: lists may be shorter than k
    evidence = st.frozensets(st.integers(0, n_evidence - 1), max_size=n_evidence)
    matches = draw(st.lists(evidence, min_size=length, max_size=length))
    return matches, n_evidence, k


@settings(max_examples=500)
@given(rankings())
def test_E8_all_metrics_stay_within_0_and_1(case: tuple[list[frozenset[int]], int, int]) -> None:
    matches, n, k = case
    s = score_question(matches, n, k)
    for value in (s.hit, s.recall, s.precision, s.mrr, s.ndcg):
        assert 0.0 <= value <= 1.0


@settings(max_examples=500)
@given(rankings(), st.data())
def test_moving_a_relevant_item_up_never_lowers_scores(
    case: tuple[list[frozenset[int]], int, int], data: st.DataObject
) -> None:
    matches, n, k = case
    relevant = [i for i, m in enumerate(matches) if m]
    if not relevant:
        return
    i = data.draw(st.sampled_from(relevant))
    if i == 0:
        return
    j = data.draw(st.integers(0, i - 1))
    if matches[j]:
        return  # only swap past an irrelevant item, which is a strict improvement
    better = list(matches)
    better[i], better[j] = better[j], better[i]
    before, after = score_question(matches, n, k), score_question(better, n, k)
    assert after.mrr >= before.mrr
    assert after.ndcg >= before.ndcg - 1e-12
    assert after.hit == before.hit
    assert after.recall == before.recall


@given(st.integers(1, 5), st.integers(1, 10))
def test_perfect_ranking_scores_one(n: int, k: int) -> None:
    # Each piece of evidence in its own chunk, at the top of the list.
    matches = [frozenset({e}) for e in range(n)]
    s = score_question(matches, n, k)
    assert s.mrr == 1.0
    assert abs(s.ndcg - 1.0) < 1e-12
    assert s.recall == min(n, k) / n
