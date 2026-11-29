"""Full pipeline on the 5-document fixture corpus with the hash embedder: no
downloads, runs in seconds, and every number is reproducible."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from retrievalbench import cli
from retrievalbench.config import RunConfig, load_config
from retrievalbench.runner import BudgetExceededError, Runner
from retrievalbench.runner import results as res
from retrievalbench.runner.grid import Pipeline
from tests.helpers import CONFIG, FIXTURES

GOLDEN = FIXTURES / "golden.json"


def _metrics(runner: Runner, run_id: str, cfg: RunConfig) -> dict[str, dict[str, float]]:
    out = {}
    for info in res.pipelines(runner.conn, run_id):
        summary = res.summarize_pipeline(runner.conn, info, 5, cfg.seed, cfg.bootstrap_resamples)
        out[info.label] = {m: round(e.mean, 6) for m, e in summary.metrics.items()}
    return out


def test_full_pipeline_runs_and_stores_every_pipeline(project: Path) -> None:
    cfg = load_config(project / "config.yaml")
    runner = Runner(cfg)
    run_id = runner.run()
    infos = res.pipelines(runner.conn, run_id)
    assert len(infos) == 9
    for info in infos:
        assert info.stats["chunks"] > 0
        assert info.stats["latency_ms_p95"] >= info.stats["latency_ms_p50"] >= 0
        assert len(res.question_results(runner.conn, run_id, info.pipeline_hash, 5)) == 20
    assert res.get_run(runner.conn, run_id)["status"] == "complete"
    assert res.stored_ks(runner.conn, run_id) == [1, 3, 5]
    # Hybrid on this corpus should find the evidence for most questions in the top 5.
    best = max(_metrics(runner, run_id, cfg).values(), key=lambda m: m["hit"])
    assert best["hit"] >= 0.8


def test_O3_two_runs_with_the_same_seed_give_identical_metrics(project: Path) -> None:
    cfg = load_config(project / "config.yaml")
    runner = Runner(cfg)
    first = _metrics(runner, runner.run(), cfg)
    second = _metrics(runner, runner.run(), cfg)
    assert first == second


def test_O4_crash_mid_run_then_resume_completes_without_redoing_work(project: Path) -> None:
    cfg = load_config(project / "config.yaml")
    finished: list[str] = []

    def crash_after_three(pipeline: Pipeline) -> None:
        finished.append(pipeline.label)
        if len(finished) == 3:
            raise KeyboardInterrupt("simulated crash")

    with pytest.raises(KeyboardInterrupt):
        Runner(cfg, after_pipeline=crash_after_three).run()

    progress: list[str] = []
    resumed = Runner(cfg, progress=progress.append)
    run_id = resumed.run(resume=True)
    assert any("resuming run" in p for p in progress)
    assert sum("already done" in p for p in progress) == 3
    assert len(res.pipelines(resumed.conn, run_id)) == 9

    fresh = Runner(cfg)
    assert _metrics(resumed, run_id, cfg) == _metrics(fresh, fresh.run(), cfg)


def test_resume_with_nothing_to_resume_starts_new(project: Path) -> None:
    cfg = load_config(project / "config.yaml")
    progress: list[str] = []
    Runner(cfg, progress=progress.append).run(resume=True)
    assert any("starting a new run" in p for p in progress)


def test_O1_paid_embedding_over_budget_stops_before_any_call(project: Path) -> None:
    cfg = load_config(project / "config.yaml")
    paid = cfg.model_copy(
        update={
            "retrievers": [cfg.retrievers[1].model_copy(update={"embedder": "openai-3-small"})],
            "budget_usd": 0.0,
        }
    )

    def must_not_encode(name: str, allow_download: bool) -> object:
        raise AssertionError("the encoder must not be created when over budget")

    with pytest.raises(BudgetExceededError, match="budget_usd"):
        Runner(paid, encoder_factory=must_not_encode).run()  # type: ignore[arg-type]


def test_split_filters_questions(project: Path) -> None:
    cfg = load_config(project / "config.yaml").model_copy(update={"split": "test"})
    runner = Runner(cfg)
    run_id = runner.run()
    info = res.pipelines(runner.conn, run_id)[0]
    n = len(res.question_results(runner.conn, run_id, info.pipeline_hash, 5))
    assert 0 < n < 20


def test_compare_pipelines_paired(project: Path) -> None:
    cfg = load_config(project / "config.yaml")
    runner = Runner(cfg)
    run_id = runner.run()
    infos = res.pipelines(runner.conn, run_id)
    diff, only_a, only_b = res.compare(
        runner.conn, infos[0], infos[2], 5, "hit", seed=1, resamples=300
    )
    assert diff.n == 20
    assert only_a == only_b == 0
    same, _, _ = res.compare(runner.conn, infos[0], infos[0], 5, "mrr", seed=1, resamples=300)
    assert same.mean == 0.0
    assert res.resolve_pipeline(runner.conn, f"{run_id}:{infos[1].pipeline_hash[:6]}") == infos[1]
    with pytest.raises(res.NotFoundError, match="pick one"):
        res.resolve_pipeline(runner.conn, run_id)


def test_golden_metrics_match_checked_in_values(project: Path) -> None:
    """Any change to chunking, retrieval or metric code that moves these numbers must
    update tests/fixtures/golden.json deliberately (regenerate with UPDATE_GOLDEN=1)."""
    import os

    cfg = load_config(project / "config.yaml")
    runner = Runner(cfg)
    got = _metrics(runner, runner.run(), cfg)
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.write_text(json.dumps(got, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    expected = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert got == expected


def _cli(args: list[str], monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(sys, "argv", ["retrievalbench", *args])
    try:
        cli.main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def test_cli_exit_codes(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(project / "config.yaml")
    assert _cli(["run", "--config", config], monkeypatch) == 0
    assert "Hit@5" in capsys.readouterr().out
    assert _cli(["runs", "--config", config], monkeypatch) == 0

    bad = project / "bad.yaml"
    bad.write_text(CONFIG.replace("overlap: 8", "overlap: 30"), encoding="utf-8")
    assert _cli(["run", "--config", str(bad)], monkeypatch) == 1
    err = capsys.readouterr().err
    assert "bad.yaml:9" in err
    assert "Traceback" not in err

    assert _cli(["compare", "nope", "nope2", "--config", config], monkeypatch) == 1

    def broken(*args: object, **kwargs: object) -> None:
        raise ZeroDivisionError("bug")

    monkeypatch.setattr(Runner, "run", broken)
    assert _cli(["run", "--config", config], monkeypatch) == 3
    assert "--debug" in capsys.readouterr().err


def test_cli_init_ingest_import(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    target = project / "new.yaml"
    assert _cli(["init", str(target)], monkeypatch) == 0
    assert _cli(["init", str(target)], monkeypatch) == 1
    assert _cli(["ingest", str(project / "corpus")], monkeypatch) == 0
    assert "5 documents" in capsys.readouterr().out
    out = project / "imported.jsonl"
    code = _cli(
        [
            "evalset",
            "import",
            str(FIXTURES / "questions.jsonl"),
            "--corpus",
            str(project / "corpus"),
            "--out",
            str(out),
        ],
        monkeypatch,
    )
    assert code == 0
    assert len(out.read_text().splitlines()) == 20
    assert _cli(["doctor", "--config", str(project / "config.yaml")], monkeypatch) == 0


def test_O13_doctor_reports_cache_size_and_cache_clean_frees_it(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from retrievalbench.doctor import run_checks

    cfg = load_config(project / "config.yaml")
    runner = Runner(cfg)
    runner.run()
    cache = next(c for c in run_checks(cfg.workdir) if c.name == "cache")
    assert "MB in" in cache.detail
    assert runner.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] > 0
    assert _cli(["cache", "clean", "--config", str(project / "config.yaml")], monkeypatch) == 0
    assert runner.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 0
    assert runner.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1  # results kept
    assert (
        _cli(["cache", "clean", "--all", "--config", str(project / "config.yaml")], monkeypatch)
        == 0
    )
    assert runner.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0
