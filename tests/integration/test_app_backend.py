"""The desktop app's backend: projects, the demo, running from the app, and the
session token that keeps other websites from triggering actions."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from retrievalbench.config import (
    ConfigError,
    FixedTokensConfig,
    MarkdownConfig,
    RecursiveConfig,
    RetrieverConfig,
    SentenceConfig,
    chunker_name,
    load_config,
)
from retrievalbench.report.data import plain_names
from retrievalbench.server import projects
from retrievalbench.server.app import create_app, project_name


def _client(project: Path | None, settings: Path) -> TestClient:
    if project is None:
        return TestClient(create_app(None, settings=settings))
    config_path = project / "config.yaml"
    app = create_app(load_config(config_path), config_path=config_path, settings=settings)
    return TestClient(app)


def _token(client: TestClient) -> dict[str, str]:
    return {"X-RB-Token": client.app.state.rb.token}  # type: ignore[attr-defined]


def test_O9_actions_need_the_session_token(project: Path, tmp_path: Path) -> None:
    c = _client(project, tmp_path / "settings.json")
    for path, body in (
        ("/api/run", {}),
        ("/api/project/demo", {}),
        ("/api/project/open", {"path": "x"}),
    ):
        assert c.post(path, json=body).status_code == 403
        assert c.post(path, json=body, headers={"X-RB-Token": "wrong"}).status_code == 403
    response = c.get("/api/project", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in {k.lower() for k in response.headers}


def test_no_project_open_shows_welcome_state(tmp_path: Path) -> None:
    c = _client(None, tmp_path / "settings.json")
    info = c.get("/api/project").json()
    assert info["open"] is False
    assert c.get("/api/runs").json() == {"items": []}
    assert c.get("/api/dataset").status_code == 409
    assert "No project" in c.get("/api/dataset").json()["detail"]


def test_open_project_by_folder_and_remember_it(project: Path, tmp_path: Path) -> None:
    settings = tmp_path / "settings.json"
    c = _client(None, settings)
    info = c.post("/api/project/open", json={"path": str(project)}, headers=_token(c)).json()
    assert info["open"] is True
    assert info["documents"] == 5
    assert info["questions"] == 20
    assert info["setups"] == 9
    assert projects.last_project(settings) == project / "config.yaml"
    empty = tmp_path / "not-a-project"
    empty.mkdir()
    bad = c.post("/api/project/open", json={"path": str(empty)}, headers=_token(c))
    assert bad.status_code == 422
    assert "config.yaml" in bad.json()["detail"]


def test_run_from_the_app_reports_progress_and_finishes(project: Path, tmp_path: Path) -> None:
    c = _client(project, tmp_path / "settings.json")
    started = c.post("/api/run", json={"resume": False}, headers=_token(c))
    assert started.status_code == 200
    deadline = time.time() + 120
    status = c.get("/api/run/status").json()
    while status["running"] and time.time() < deadline:
        time.sleep(0.2)
        status = c.get("/api/run/status").json()
    assert status["error"] is None
    assert status["run_id"]
    assert status["done"] == status["total"] == 9
    assert any("[9/9]" in line for line in status["log"])
    runs = c.get("/api/runs").json()["items"]
    assert runs[0]["run_id"] == status["run_id"]
    assert runs[0]["best_name"]  # plain words, not a config string
    assert c.get("/api/project").json()["complete_runs"] == 1


def test_run_errors_are_shown_not_raised(project: Path, tmp_path: Path) -> None:
    (project / "work" / "evalset.jsonl").unlink()
    c = _client(project, tmp_path / "settings.json")
    c.post("/api/run", json={}, headers=_token(c))
    deadline = time.time() + 60
    status = c.get("/api/run/status").json()
    while status["running"] and time.time() < deadline:
        time.sleep(0.1)
        status = c.get("/api/run/status").json()
    assert "evaluation set" in status["error"]


def test_demo_is_copied_once_and_opens(tmp_path: Path) -> None:
    if projects.demo_source() is None:
        pytest.skip("demo files not present")
    config_path = projects.setup_demo(tmp_path / "demo")
    config = load_config(config_path)
    assert len(list((tmp_path / "demo" / "corpus").glob("*.txt"))) == 16
    assert config.evalset.is_file()
    assert len(config.retrievers) == 5
    assert projects.setup_demo(tmp_path / "demo") == config_path  # second call reuses it


def test_find_config_and_project_names(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="retrievalbench init"):
        projects.find_config(tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "demo.yaml").write_text("x: 1", encoding="utf-8")
    assert projects.find_config(tmp_path) == tmp_path / "configs" / "demo.yaml"
    assert project_name(tmp_path / "configs" / "demo.yaml") == "demo"
    assert project_name(tmp_path / "config.yaml") == tmp_path.name
    assert projects.last_project(tmp_path / "missing.json") is None


def test_plain_names_for_every_chunker_and_retriever() -> None:
    assert (
        chunker_name(FixedTokensConfig(size=128, overlap=16))
        == "Fixed size, 128 tokens, 16 overlap"
    )
    assert chunker_name(FixedTokensConfig(size=64)) == "Fixed size, 64 tokens"
    assert chunker_name(SentenceConfig(max_tokens=100)) == "Whole sentences, up to 100 tokens"
    assert chunker_name(RecursiveConfig(size=256)) == "Paragraphs first, up to 256 tokens"
    assert chunker_name(MarkdownConfig(size=96)) == "Markdown sections, up to 96 tokens"
    assert RetrieverConfig(kind="bm25").name() == "Keyword search (BM25)"
    assert RetrieverConfig(kind="dense", embedder="minilm").name() == "Meaning search (MiniLM)"
    assert RetrieverConfig(kind="hybrid", embedder="bge-small-en", rerank="m").name() == (
        "Hybrid: keyword + BGE small, reranked"
    )
    stored = {"chunker": {"kind": "recursive", "size": 256}, "retriever": {"kind": "bm25"}}
    assert plain_names(stored) == ("Paragraphs first, up to 256 tokens", "Keyword search (BM25)")
