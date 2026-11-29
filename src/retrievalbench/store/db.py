"""SQLite access and atomic file writes.

One SQLite file holds the embedding cache, chunk checkpoints and run results. WAL
mode lets the dashboard read while a run writes, and every multi-row write is a
single transaction, so a crash never leaves half a stage behind (O5).
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    model TEXT NOT NULL,
    revision TEXT NOT NULL,
    prefix TEXT NOT NULL,
    text_sha256 TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (model, revision, prefix, text_sha256)
);
CREATE TABLE IF NOT EXISTS chunk_sets (
    corpus_hash TEXT NOT NULL,
    chunker_hash TEXT NOT NULL,
    chunks_json TEXT NOT NULL,
    dropped_empty INTEGER NOT NULL,
    PRIMARY KEY (corpus_hash, chunker_hash)
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    config_json TEXT NOT NULL,
    manifest_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS pipelines (
    run_id TEXT NOT NULL,
    pipeline_hash TEXT NOT NULL,
    label TEXT NOT NULL,
    config_json TEXT NOT NULL,
    stats_json TEXT NOT NULL,
    PRIMARY KEY (run_id, pipeline_hash)
);
CREATE TABLE IF NOT EXISTS rankings (
    run_id TEXT NOT NULL,
    pipeline_hash TEXT NOT NULL,
    question_id TEXT NOT NULL,
    ranked_json TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    PRIMARY KEY (run_id, pipeline_hash, question_id)
);
CREATE TABLE IF NOT EXISTS question_results (
    run_id TEXT NOT NULL,
    pipeline_hash TEXT NOT NULL,
    k INTEGER NOT NULL,
    question_id TEXT NOT NULL,
    question_type TEXT NOT NULL,
    doc_ids TEXT NOT NULL,
    hit REAL NOT NULL,
    recall REAL NOT NULL,
    precision REAL NOT NULL,
    mrr REAL NOT NULL,
    ndcg REAL NOT NULL,
    first_hit_rank INTEGER,
    evidence_covered INTEGER NOT NULL,
    evidence_total INTEGER NOT NULL,
    credited_positions INTEGER NOT NULL,
    matches_json TEXT NOT NULL,
    PRIMARY KEY (run_id, pipeline_hash, k, question_id)
);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    # NORMAL is durable at transaction boundaries in WAL mode, which is what
    # checkpoints need, and much faster than FULL for the embedding cache.
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(SCHEMA)
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    conn.execute("COMMIT")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write to a temp file in the same folder, then rename over the target.

    Readers see either the old file or the new one, never a partial write, because
    a rename within one filesystem is atomic.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))
