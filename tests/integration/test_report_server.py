from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from retrievalbench.config import load_config
from retrievalbench.report.charts import MARKERS, dot_whisker, marker, rate_by_k
from retrievalbench.report.data import overlap_bucket, run_overview
from retrievalbench.report.html import write_report
from retrievalbench.runner import Runner
from retrievalbench.server.app import create_app


@pytest.fixture
def finished(project: Path) -> tuple[Path, str]:
    cfg = load_config(project / "config.yaml")
    return project, Runner(cfg).run()


def test_report_writes_html_csv_json(finished: tuple[Path, str]) -> None:
    project, run_id = finished
    cfg = load_config(project / "config.yaml")
    overview = run_overview(Runner(cfg).conn, run_id, cfg.seed, 300)
    paths = write_report(overview, project / "report")
    html = paths[0].read_text(encoding="utf-8")
    assert "<title>RetrievalBench report" in html
    assert "@font-face" in html
    assert "font-display: swap" in html
    assert "https://" not in html.split("<body>")[0]  # nothing loaded from a CDN (U2)
    assert "@media print" in html
    assert "Only 20 questions" in html  # E6 warning reaches the report
    assert "by question type" in html  # E11 breakdown is always present
    rows = list(csv.DictReader(paths[1].open(encoding="utf-8")))
    assert len(rows) == 9
    assert {"hit", "hit_low", "hit_high", "latency_ms_p95"} <= set(rows[0])
    data = json.loads(paths[2].read_text(encoding="utf-8"))
    assert data["run_id"] == run_id
    lowered = html.lower()
    for mark in ("claude", "generated with", "made with ai"):
        assert mark not in lowered


def test_U1_rate_axes_span_zero_to_one_and_intervals_are_drawn() -> None:
    est = {"mean": 0.62, "low": 0.55, "high": 0.70, "n": 100}
    svg = dot_whisker([{"label": "a", "estimate": est}], "Hit@5")
    assert ">0.0</text>" in svg
    assert ">1.0</text>" in svg
    assert "95% bootstrap intervals" in svg
    curve = rate_by_k([{"label": "a", "points": [est, est]}], [1, 5], "Hit@k")
    assert ">0.0</text>" in curve
    assert ">1.0</text>" in curve


def test_U3_each_series_has_its_own_marker_and_a_direct_label() -> None:
    est = {"mean": 0.5, "low": 0.4, "high": 0.6, "n": 10}
    series = [{"label": f"pipeline-{i}", "points": [est]} for i in range(8)]
    svg = rate_by_k(series, [5], "Hit@k")
    for i in range(8):
        assert f">pipeline-{i}</text>" in svg
    shapes = {marker(shape, 0, 0, "x")[:8] for shape in MARKERS}
    assert len(MARKERS) == 8
    assert len(shapes) >= 3  # circles, rects, polygons and paths


def test_overlap_buckets() -> None:
    assert overlap_bucket(None) is None
    assert overlap_bucket(0.05) == "0.0-0.2"
    assert overlap_bucket(1.0) == "0.6-1.0"


@pytest.fixture
def client(finished: tuple[Path, str]) -> tuple[TestClient, str]:
    project, run_id = finished
    static = project / "static"
    (static / "assets").mkdir(parents=True)
    (static / "index.html").write_text("<!doctype html><title>dash</title>", encoding="utf-8")
    (static / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (static / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    (project / "secret.txt").write_text("do not serve", encoding="utf-8")
    app = create_app(load_config(project / "config.yaml"), static_dir=static)
    return TestClient(app), run_id


def test_api_runs_and_run_detail(client: tuple[TestClient, str]) -> None:
    c, run_id = client
    runs = c.get("/api/runs").json()["items"]
    assert runs[0]["run_id"] == run_id
    assert runs[0]["pipelines"] == 9
    detail = c.get(f"/api/runs/{run_id}", params={"k": 3}).json()
    assert detail["k"] == 3
    assert len(detail["pipelines"]) == 9
    assert {"hit", "mrr"} <= set(detail["pipelines"][0]["metrics"])
    assert c.get("/api/runs/nope").status_code == 404


def test_O10_questions_are_paginated_filtered_and_sorted_on_the_server(
    client: tuple[TestClient, str],
) -> None:
    c, run_id = client
    pipeline = c.get(f"/api/runs/{run_id}").json()["pipelines"][0]["pipeline_hash"]
    page = c.get(f"/api/runs/{run_id}/questions", params={"pipeline": pipeline, "limit": 5}).json()
    assert page["total"] == 20
    assert len(page["items"]) == 5
    misses = c.get(
        f"/api/runs/{run_id}/questions", params={"pipeline": pipeline, "outcome": "miss"}
    ).json()
    assert all(item["hit"] == 0 for item in misses["items"])
    found = c.get(
        f"/api/runs/{run_id}/questions", params={"pipeline": pipeline, "search": "lexer"}
    ).json()
    assert found["total"] == 1
    ranked = c.get(
        f"/api/runs/{run_id}/questions",
        params={"pipeline": pipeline, "sort": "-rank", "limit": 200},
    ).json()["items"]
    assert ranked[0]["rank"] is None or ranked[0]["rank"] >= ranked[-1]["rank"]
    assert (
        c.get(
            f"/api/runs/{run_id}/questions", params={"pipeline": pipeline, "limit": 5000}
        ).status_code
        == 422
    )  # O10


def test_api_question_detail_shows_gold_and_ranked_chunks(client: tuple[TestClient, str]) -> None:
    c, run_id = client
    pipeline = c.get(f"/api/runs/{run_id}").json()["pipelines"][0]["pipeline_hash"]
    qid = c.get(f"/api/runs/{run_id}/questions", params={"pipeline": pipeline}).json()["items"][0][
        "question_id"
    ]
    detail = c.get(f"/api/runs/{run_id}/questions/{qid}", params={"pipeline": pipeline}).json()
    assert detail["gold"][0]["span"]
    assert len(detail["retrieved"]) <= 5
    assert all("text" in r and "matches" in r for r in detail["retrieved"])
    assert (
        c.get(f"/api/runs/{run_id}/questions/missing", params={"pipeline": pipeline}).status_code
        == 404
    )


def test_api_compare_dataset_doctor(client: tuple[TestClient, str]) -> None:
    c, run_id = client
    hashes = [p["pipeline_hash"] for p in c.get(f"/api/runs/{run_id}").json()["pipelines"]]
    diff = c.get(
        "/api/compare", params={"a": f"{run_id}:{hashes[0]}", "b": f"{run_id}:{hashes[1]}"}
    ).json()
    assert diff["difference"]["n"] == 20
    assert c.get("/api/compare", params={"a": "x", "b": "y", "metric": "f1"}).status_code == 422
    data = c.get("/api/dataset").json()
    assert data["documents"] == 5
    assert data["questions"] == 20
    assert c.get("/api/doctor").json()["checks"]
    assert c.get("/api/unknown").status_code == 404


def test_O9_static_files_cannot_escape_their_folder(client: tuple[TestClient, str]) -> None:
    c, _ = client
    assert c.get("/").status_code == 200
    assert c.get("/assets/app.js").status_code == 200
    for path in (
        "/assets/../../secret.txt",
        "/assets/%2e%2e/%2e%2e/secret.txt",
        "/assets/..%2f..%2fsecret.txt",
        "/assets/../index.html/../../config.yaml",
    ):
        response = c.get(path)
        assert response.status_code == 404, path
        assert "do not serve" not in response.text


def test_O9_no_cors_headers_and_localhost_only(client: tuple[TestClient, str]) -> None:
    c, _ = client
    response = c.get("/api/runs", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in {k.lower() for k in response.headers}
    import inspect

    from retrievalbench import cli

    source = inspect.getsource(cli.serve)
    assert 'host="127.0.0.1"' in source
    assert "0.0.0.0" not in source.replace("Never 0.0.0.0", "")


def test_api_runs_list_has_best_hit_headline(client: tuple[TestClient, str]) -> None:
    c, run_id = client
    item = c.get("/api/runs").json()["items"][0]
    best = max(
        p["metrics"]["hit"]["mean"] for p in c.get(f"/api/runs/{run_id}").json()["pipelines"]
    )
    assert item["k"] == 5
    assert item["best_hit"] == pytest.approx(best)
