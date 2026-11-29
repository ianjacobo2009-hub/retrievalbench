from __future__ import annotations

import pytest

from retrievalbench.metrics.evaluate import QuestionResult, evaluate_question
from retrievalbench.metrics.ranking import score_question
from retrievalbench.metrics.stats import (
    bootstrap_mean,
    bootstrap_ratio,
    median_first_hit_rank,
    metric_values,
    paired_bootstrap,
    sample_size_warning,
    summarize,
)
from retrievalbench.models import Question, QuestionType
from tests.helpers import gold, ranked


def _result(
    qid: str, matches: list[frozenset[int]], n_evidence: int, k: int, qtype: str = "factoid"
) -> QuestionResult:
    return QuestionResult(
        question_id=qid,
        question_type=qtype,
        doc_ids=("d",),
        k=k,
        scores=score_question(matches, n_evidence, k),
        matches=tuple(matches),
    )


HIT = [frozenset({0})]
MISS: list[frozenset[int]] = [frozenset()]


def test_bootstrap_is_seeded_and_brackets_the_mean() -> None:
    values = [1.0] * 60 + [0.0] * 40
    a = bootstrap_mean(values, seed=7, resamples=2000)
    b = bootstrap_mean(values, seed=7, resamples=2000)
    assert a == b
    assert a.mean == pytest.approx(0.6)
    assert a.low < 0.6 < a.high
    # Normal approximation: sd of a proportion = sqrt(.6*.4/100) = 0.049, so the 95%
    # interval is roughly 0.6 +/- 0.096. Percentile bootstrap should be close.
    assert a.low == pytest.approx(0.504, abs=0.03)
    assert a.high == pytest.approx(0.696, abs=0.03)


def test_bootstrap_empty_input() -> None:
    assert bootstrap_mean([], seed=0).n == 0


def test_E6_paired_bootstrap_reports_difference_with_interval() -> None:
    a = [0.0] * 50 + [1.0] * 50
    b = [1.0] * 70 + [0.0] * 30  # b better on 20 net questions
    d = paired_bootstrap(a, b, seed=1, resamples=2000)
    assert d.mean == pytest.approx(0.2)
    assert d.low <= d.mean <= d.high
    assert d.n == 100
    with pytest.raises(ValueError, match="same questions"):
        paired_bootstrap([1.0], [1.0, 0.0], seed=1)


def test_E6_identical_runs_have_zero_difference() -> None:
    v = [1.0, 0.0, 1.0, 1.0]
    d = paired_bootstrap(v, v, seed=3, resamples=500)
    assert (d.mean, d.low, d.high) == (0.0, 0.0, 0.0)
    assert d.share_not_better == 1.0


def test_E6_warning_below_200_questions() -> None:
    assert sample_size_warning(199) is not None
    assert sample_size_warning(200) is None
    results = [_result(f"q{i}", HIT, 1, 1) for i in range(10)]
    assert summarize(results, seed=0, resamples=200).warnings


def test_E10_macro_is_default_and_micro_differs_for_recall() -> None:
    # q1: 1 evidence, found (recall 1). q2: 3 evidence, 1 found (recall 1/3).
    # macro recall = (1 + 1/3) / 2 = 0.6667 ; micro = (1 + 1) / (1 + 3) = 0.5
    results = [
        _result("q1", HIT, 1, 3),
        _result("q2", [frozenset({2}), frozenset(), frozenset()], 3, 3),
    ]
    macro = summarize(results, seed=0, resamples=500)
    micro = summarize(results, seed=0, resamples=500, averaging="micro")
    assert macro.averaging == "macro"
    assert macro.metrics["recall"].mean == pytest.approx(2 / 3)
    assert micro.metrics["recall"].mean == pytest.approx(0.5)
    assert micro.metrics["recall"].low <= 0.5 <= micro.metrics["recall"].high
    # precision micro = credited (1 + 1) / slots (3 + 3) = 1/3 ; same as macro here
    assert micro.metrics["precision"].mean == pytest.approx(1 / 3)
    # hit is per-question, so micro == macro
    assert micro.metrics["hit"].mean == macro.metrics["hit"].mean


def test_bootstrap_ratio_zero_denominator() -> None:
    assert bootstrap_ratio([], [], seed=0).mean == 0.0
    assert bootstrap_ratio([0.0], [0.0], seed=0).mean == 0.0


def test_E11_breakdown_by_question_type_is_always_present() -> None:
    results = [_result(f"f{i}", HIT, 1, 1, "factoid") for i in range(5)] + [
        _result(f"n{i}", MISS, 1, 1, "negation") for i in range(5)
    ]
    s = summarize(results, seed=0, resamples=200)
    assert s.metrics["hit"].mean == pytest.approx(0.5)
    # The average hides that negation questions fail completely.
    assert s.by_question_type["factoid"]["hit"].mean == 1.0
    assert s.by_question_type["negation"]["hit"].mean == 0.0
    assert set(s.by_document) == {"d"}


def test_median_first_hit_rank() -> None:
    at = lambda r: [frozenset()] * (r - 1) + [frozenset({0})]  # noqa: E731
    results = [_result("a", at(1), 1, 5), _result("b", at(3), 1, 5), _result("c", MISS, 1, 5)]
    # ranks 1, 3, inf -> median 3
    assert median_first_hit_rank(results) == 3.0
    mostly_missed = [_result("a", at(1), 1, 5), _result("b", MISS, 1, 5)]
    assert median_first_hit_rank(mostly_missed) is None
    assert median_first_hit_rank([]) is None


def test_unknown_metric_rejected() -> None:
    with pytest.raises(ValueError, match="unknown metric"):
        metric_values([], "accuracy")


def test_evaluate_question_end_to_end() -> None:
    q = Question(
        question_id="q1",
        text="When?",
        gold_spans=(gold("d", 10, 30),),
        question_type=QuestionType.NUMERIC,
    )
    r = evaluate_question(q, ranked("d", [(100, 200), (5, 40)]), k=5)
    assert r.scores.mrr == pytest.approx(0.5)
    assert r.question_type == "numeric"
    assert r.doc_ids == ("d",)


def test_bootstrap_paths_agree_for_discrete_and_continuous_values() -> None:
    import numpy as np

    rng = np.random.default_rng(0)
    continuous = rng.random(400).tolist()  # 400 distinct values: index resampling
    binned = [round(v, 1) for v in continuous]  # 11 distinct values: multinomial path
    a = bootstrap_mean(continuous, seed=1, resamples=4000)
    b = bootstrap_mean(binned, seed=1, resamples=4000)
    # sd of a uniform(0, 1) mean over 400 draws = sqrt(1/12/400) = 0.0144, so the
    # interval is about +/- 0.028 wide either way.
    for est in (a, b):
        assert est.high - est.low == pytest.approx(2 * 1.96 * 0.0144, abs=0.008)
