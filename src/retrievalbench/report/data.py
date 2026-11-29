"""The numbers behind the report and the dashboard, computed one way for both."""

from __future__ import annotations

import sqlite3
from collections import Counter, defaultdict
from typing import Any

from pydantic import TypeAdapter

from retrievalbench.config import ChunkerConfig, RetrieverConfig, chunker_name
from retrievalbench.metrics.evaluate import QuestionResult
from retrievalbench.metrics.stats import METRICS, Estimate, bootstrap_mean, summarize
from retrievalbench.models import Document, Question
from retrievalbench.runner import results as res

# Buckets for the share of a question's words found in its evidence (E3): results
# that only hold for high-overlap questions mostly measure word matching.
OVERLAP_BUCKETS = ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 1.01))


def estimate_json(e: Estimate) -> dict[str, float | int]:
    return {"mean": e.mean, "low": e.low, "high": e.high, "n": e.n}


def overlap_bucket(value: float | None) -> str | None:
    if value is None:
        return None
    for low, high in OVERLAP_BUCKETS:
        if low <= value < high:
            return f"{low:.1f}-{min(high, 1.0):.1f}"
    return None


_CHUNKER: TypeAdapter[ChunkerConfig] = TypeAdapter(ChunkerConfig)


def plain_names(config: dict[str, Any]) -> tuple[str, str]:
    """(how documents are split, how it searches) for a stored pipeline config."""
    chunker = _CHUNKER.validate_python(config["chunker"])
    retriever = RetrieverConfig.model_validate(config["retriever"])
    return chunker_name(chunker), retriever.name()


def default_k(ks: list[int]) -> int:
    return 5 if 5 in ks else max(ks)


def _by_overlap(
    results: list[QuestionResult], questions: dict[str, Question], seed: int, resamples: int
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[float]] = defaultdict(list)
    for r in results:
        q = questions.get(r.question_id)
        bucket = overlap_bucket(q.lexical_overlap if q else None)
        if bucket:
            groups[bucket].append(r.scores.hit)
    return {b: estimate_json(bootstrap_mean(v, seed, resamples)) for b, v in sorted(groups.items())}


def run_overview(
    conn: sqlite3.Connection,
    run_id: str,
    seed: int,
    resamples: int,
    k: int | None = None,
    questions: dict[str, Question] | None = None,
) -> dict[str, Any]:
    run = res.get_run(conn, run_id)
    ks = res.stored_ks(conn, run_id)
    if not ks:
        return {**run, "ks": [], "k": None, "pipelines": [], "warnings": [], "n_questions": 0}
    k = k if k in ks else default_k(ks)
    pipelines = []
    warnings: set[str] = set()
    n_questions = 0
    for info in res.pipelines(conn, run_id):
        per_k = {kk: res.question_results(conn, run_id, info.pipeline_hash, kk) for kk in ks}
        summary = summarize(per_k[k], seed, resamples)
        n_questions = summary.n
        warnings.update(summary.warnings)
        split_name, search_name = plain_names(info.config)
        # Pipeline-specific notes (truncation, language) say which setup they are about.
        warnings.update(
            f"{split_name} + {search_name}: {w}" for w in info.stats.get("warnings", [])
        )
        curve = [
            {
                "k": kk,
                "hit": estimate_json(
                    bootstrap_mean([r.scores.hit for r in per_k[kk]], seed, resamples)
                ),
                "recall": estimate_json(
                    bootstrap_mean([r.scores.recall for r in per_k[kk]], seed, resamples)
                ),
            }
            for kk in ks
        ]
        pipelines.append(
            {
                "pipeline_hash": info.pipeline_hash,
                "label": info.label,
                "chunker_name": split_name,
                "retriever_name": search_name,
                "config": info.config,
                "stats": info.stats,
                "metrics": {m: estimate_json(e) for m, e in summary.metrics.items()},
                "by_type": {
                    t: {m: estimate_json(e) for m, e in ms.items()}
                    for t, ms in summary.by_question_type.items()
                },
                "by_overlap": _by_overlap(per_k[k], questions or {}, seed, resamples),
                "median_first_hit_rank": summary.median_first_hit_rank,
                "curve": curve,
            }
        )
    return {
        **run,
        "ks": ks,
        "k": k,
        "metrics": list(METRICS),
        "n_questions": n_questions,
        "pipelines": pipelines,
        "warnings": sorted(warnings),
    }


def dataset_overview(
    documents: list[Document], questions: list[Question], rejected: dict[str, int] | None = None
) -> dict[str, Any]:
    chars = [len(d.text) for d in documents]
    overlaps = [q.lexical_overlap for q in questions if q.lexical_overlap is not None]
    return {
        "documents": len(documents),
        "characters": sum(chars),
        "median_document_chars": sorted(chars)[len(chars) // 2] if chars else 0,
        "languages": dict(Counter(d.language for d in documents)),
        "questions": len(questions),
        "by_type": dict(Counter(q.question_type.value for q in questions)),
        "by_split": dict(Counter(q.split.value for q in questions)),
        "by_origin": dict(Counter(q.origin.value for q in questions)),
        "validated": sum(q.validated for q in questions),
        "multi_evidence": sum(q.evidence_count > 1 for q in questions),
        "with_duplicate_locations": sum(len(q.gold_spans) > q.evidence_count for q in questions),
        "overlap_buckets": dict(Counter(overlap_bucket(v) for v in overlaps)),
        "rejected": rejected or {},
        "documents_list": [
            {
                "doc_id": d.doc_id,
                "source_path": d.source_path,
                "language": d.language,
                "characters": len(d.text),
            }
            for d in sorted(documents, key=lambda d: d.source_path)
        ],
    }


def summary_rows(overview: dict[str, Any]) -> list[dict[str, Any]]:
    """Flat rows (one per pipeline) for CSV export and the static report table."""
    rows = []
    for p in overview["pipelines"]:
        row: dict[str, Any] = {
            "run_id": overview["run_id"],
            "pipeline": p["label"],
            "k": overview["k"],
            "n": overview["n_questions"],
        }
        for m in overview["metrics"]:
            e = p["metrics"][m]
            row[m] = round(e["mean"], 3)
            row[f"{m}_low"] = round(e["low"], 3)
            row[f"{m}_high"] = round(e["high"], 3)
        for key in (
            "chunks",
            "chunks_per_document",
            "index_build_seconds",
            "index_bytes",
            "latency_ms_p50",
            "latency_ms_p95",
        ):
            row[key] = p["stats"].get(key)
        row["median_first_hit_rank"] = p["median_first_hit_rank"]
        rows.append(row)
    return rows
