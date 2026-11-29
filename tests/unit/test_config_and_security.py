from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path

import pytest

from retrievalbench.config import ConfigError, RetrieverConfig, load_config
from retrievalbench.log import RedactingFormatter, contains_secret, redact
from retrievalbench.runner.manifest import SecretInManifestError, assert_no_secrets, build_manifest
from retrievalbench.store.db import atomic_write_text, connect, transaction

GOOD = """\
corpus: docs
evalset: q.jsonl
chunkers:
  - {kind: fixed_tokens, size: 64, overlap: 8}
retrievers:
  - {kind: bm25}
  - {kind: dense, embedder: fake-hash}
"""


def test_config_loads_and_resolves_paths_relative_to_the_file(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "config.yaml"
    path.parent.mkdir()
    path.write_text(GOOD, encoding="utf-8")
    cfg = load_config(path)
    assert cfg.corpus == (tmp_path / "sub" / "docs").resolve()
    assert cfg.top_k == [1, 3, 5, 10]


def test_O11_validation_errors_point_at_the_line(tmp_path: Path) -> None:
    bad = GOOD.replace("overlap: 8", "overlap: 40").replace("embedder: fake-hash", "embedder: nope")
    path = tmp_path / "config.yaml"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ConfigError) as info:
        load_config(path)
    message = str(info.value)
    assert f"{path}:4: chunkers.0" in message
    assert "less than half" in message
    assert f"{path}:7: retrievers.1" in message
    assert "unknown embedder" in message


def test_O11_broken_yaml_and_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("corpus: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(path)
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "missing.yaml")
    path.write_text("- just a list\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(path)


def test_O11_unknown_keys_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(GOOD + "chunk_sise: 100\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="chunk_sise"):
        load_config(path)


def test_retriever_config_rules() -> None:
    with pytest.raises(ValueError, match="does not use an embedder"):
        RetrieverConfig(kind="bm25", embedder="minilm")
    with pytest.raises(ValueError, match="needs `embedder`"):
        RetrieverConfig(kind="dense")
    assert (
        RetrieverConfig(kind="hybrid", embedder="minilm", rerank="x").label()
        == "hybrid:minilm+rerank"
    )


def test_O2_redaction_masks_key_shapes_and_env_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_SERVICE_TOKEN", "plain-looking-value-123")
    text = (
        "key sk-abcdefghijklmnopqrstuvwx and Authorization: Bearer abcdefghijklmnop1234 "
        "api_key=hunter22 token: plain-looking-value-123"
    )
    out = redact(text)
    for secret in (
        "sk-abcdefghijklmnopqrstuvwx",
        "abcdefghijklmnop1234",
        "hunter22",
        "plain-looking-value-123",
    ):
        assert secret not in out
    assert contains_secret(text)
    assert not contains_secret("hit@5 = 0.812 for fixed_tokens(size=128)")


def test_O2_logger_never_prints_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-live-should-never-appear-0000")
    record = logging.LogRecord(
        "x",
        logging.ERROR,
        __file__,
        1,
        "request failed with %s",
        ("sk-live-should-never-appear-0000",),
        None,
    )
    assert "sk-live" not in RedactingFormatter("%(message)s").format(record)


def test_O2_manifest_contains_no_key_like_strings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-abcdefghijklmnopqrstuvwxyz")
    path = tmp_path / "config.yaml"
    path.write_text(GOOD, encoding="utf-8")
    manifest = build_manifest(load_config(path), "corpus123", "evalset456")
    dumped = json.dumps(manifest)
    assert "sk-test" not in dumped
    assert not contains_secret(dumped)
    for field in (
        "git_sha",
        "packages",
        "config_hash",
        "seed",
        "corpus_hash",
        "evalset_hash",
        "models",
    ):
        assert field in manifest  # O3
    with pytest.raises(SecretInManifestError):
        assert_no_secrets({"note": "api_key=abc123secret"})


def test_O5_database_uses_wal_and_rolls_back_failed_transactions(tmp_path: Path) -> None:
    conn = connect(tmp_path / "db.sqlite")
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"

    def write_then_crash() -> None:
        with transaction(conn):
            conn.execute("INSERT INTO runs VALUES ('r', 't', 's', '{}', '{}')")
            raise RuntimeError("crash mid-write")

    with pytest.raises(RuntimeError):
        write_then_crash()
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0


def test_O5_two_connections_see_committed_rows(tmp_path: Path) -> None:
    a, b = connect(tmp_path / "db.sqlite"), connect(tmp_path / "db.sqlite")
    with transaction(a):
        a.execute("INSERT INTO runs VALUES ('r', 't', 's', '{}', '{}')")
    assert b.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
    with pytest.raises(sqlite3.IntegrityError), transaction(b):
        b.execute("INSERT INTO runs VALUES ('r', 't', 's', '{}', '{}')")


def test_O5_atomic_write_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "out" / "results.json"
    atomic_write_text(target, "old")

    def boom(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", boom)
    with pytest.raises(OSError, match="disk full"):
        atomic_write_text(target, "new")
    assert target.read_text() == "old"
    assert [p.name for p in target.parent.iterdir()] == ["results.json"]
