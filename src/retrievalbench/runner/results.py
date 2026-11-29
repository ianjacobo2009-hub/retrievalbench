"""Read stored runs back as QuestionResults for reports, comparison and the dashboard."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from retrievalbench.metrics.evaluate import QuestionResult
from retrievalbench.metrics.ranking import QuestionScores
from retrievalbench.metrics.stats import Difference, Summary, paired_bootstrap, summarize


class NotFoundError(LookupError):
    pass


@dataclass(frozen=True)
class PipelineInfo:
    run_id: str
    pipeline_hash: str
    label: str
    config: dict[str, Any]
    stats: dict[str, Any]


def list_runs(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT r.run_id, r.created_at, r.status, r.manifest_json, COUNT(p.pipeline_hash) AS n "
        "FROM runs r LEFT JOIN pipelines p USING (run_id) GROUP BY r.run_id "
        "ORDER BY r.created_at DESC"
    )
    return [
        {
            "run_id": r["run_id"],
            "created_at": r["created_at"],
            "status": r["status"],
            "pipelines": r["n"],
            "manifest": json.loads(r["manifest_json"]),
        }
        for r in rows
    ]


def get_run(conn: sqlite3.Connection, run_id: str) -> dict[str, Any]:
    row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise NotFoundError(f"no run {run_id!r}; `retrievalbench runs` lists the stored runs")
    return {
        "run_id": row["run_id"],
        "created_at": row["created_at"],
        "status": row["status"],
        "config": json.loads(row["config_json"]),
        "manifest": json.loads(row["manifest_json"]),
    }


def latest_run_id(conn: sqlite3.Connection) -> str:
    row = conn.execute(
        "SELECT run_id FROM runs WHERE status='complete' ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    if row is None:
        raise NotFoundError("no completed runs yet; start one with `retrievalbench run`")
    return str(row["run_id"])


def pipelines(conn: sqlite3.Connection, run_id: str) -> list[PipelineInfo]:
    rows = conn.execute(
        "SELECT * FROM pipelines WHERE run_id = ? ORDER BY rowid", (run_id,)
    ).fetchall()
    return [
        PipelineInfo(
            run_id=r["run_id"],
            pipeline_hash=r["pipeline_hash"],
            label=r["label"],
            config=json.loads(r["config_json"]),
            stats=json.loads(r["stats_json"]),
        )
        for r in rows
    ]


def resolve_pipeline(conn: sqlite3.Connection, ref: str) -> PipelineInfo:
    """`RUN` (a run with one pipeline) or `RUN:PIPELINE` (hash prefix or exact label)."""
    run_id, _, which = ref.partition(":")
    found = pipelines(conn, run_id)
    if not found:
        raise NotFoundError(f"no pipelines stored for run {run_id!r}")
    if not which:
        if len(found) == 1:
            return found[0]
        options = "\n".join(f"  {run_id}:{p.pipeline_hash[:8]}  {p.label}" for p in found)
        raise NotFoundError(f"run {run_id} has {len(found)} pipelines; pick one:\n{options}")
    matches = [p for p in found if p.pipeline_hash.startswith(which) or p.label == which]
    if len(matches) != 1:
        raise NotFoundError(f"{which!r} matches {len(matches)} pipelines in run {run_id}")
    return matches[0]


def question_results(
    conn: sqlite3.Connection, run_id: str, pipeline_hash: str, k: int
) -> list[QuestionResult]:
    rows = conn.execute(
        "SELECT * FROM question_results WHERE run_id=? AND pipeline_hash=? AND k=? "
        "ORDER BY question_id",
        (run_id, pipeline_hash, k),
    )
    return [
        QuestionResult(
            question_id=r["question_id"],
            question_type=r["question_type"],
            doc_ids=tuple(json.loads(r["doc_ids"])),
            k=r["k"],
            scores=QuestionScores(
                hit=r["hit"],
                recall=r["recall"],
                precision=r["precision"],
                mrr=r["mrr"],
                ndcg=r["ndcg"],
                first_hit_rank=r["first_hit_rank"],
                evidence_covered=r["evidence_covered"],
                evidence_total=r["evidence_total"],
                credited_positions=r["credited_positions"],
            ),
            matches=tuple(frozenset(m) for m in json.loads(r["matches_json"])),
        )
        for r in rows
    ]


def stored_ks(conn: sqlite3.Connection, run_id: str) -> list[int]:
    rows = conn.execute(
        "SELECT DISTINCT k FROM question_results WHERE run_id=? ORDER BY k", (run_id,)
    )
    return [int(r["k"]) for r in rows]


def summarize_pipeline(
    conn: sqlite3.Connection, info: PipelineInfo, k: int, seed: int, resamples: int
) -> Summary:
    return summarize(question_results(conn, info.run_id, info.pipeline_hash, k), seed, resamples)


def compare(
    conn: sqlite3.Connection,
    a: PipelineInfo,
    b: PipelineInfo,
    k: int,
    metric: str,
    seed: int,
    resamples: int = 10_000,
) -> tuple[Difference, int, int]:
    """Paired difference b - a over the questions both pipelines answered.

    Returns the difference plus how many questions were only in a or only in b,
    so a comparison across different evaluation sets is visible rather than silent.
    """
    ra = {r.question_id: r for r in question_results(conn, a.run_id, a.pipeline_hash, k)}
    rb = {r.question_id: r for r in question_results(conn, b.run_id, b.pipeline_hash, k)}
    shared = sorted(ra.keys() & rb.keys())
    if not shared:
        raise NotFoundError("the two pipelines have no questions in common at this k")
    values_a = [float(getattr(ra[q].scores, metric)) for q in shared]
    values_b = [float(getattr(rb[q].scores, metric)) for q in shared]
    diff = paired_bootstrap(values_a, values_b, seed=seed, resamples=resamples)
    return diff, len(ra.keys() - rb.keys()), len(rb.keys() - ra.keys())
