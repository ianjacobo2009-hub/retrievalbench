"""Run every pipeline in a config and store per-question results.

Stages: ingest -> chunk -> embed -> index -> retrieve -> score. Chunk sets and
embeddings are cached in SQLite as they are produced, and each finished pipeline is
committed in one transaction. After a crash, `--resume` skips finished pipelines
and re-embeds nothing that was already cached (O4).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

from retrievalbench.chunking import check_max_length, chunk_corpus
from retrievalbench.chunking.tokens import TokenCounter, default_counter
from retrievalbench.config import ConfigError, RetrieverConfig, RunConfig
from retrievalbench.embedding.backends import Encoder, make_encoder
from retrievalbench.embedding.cache import Embedder
from retrievalbench.embedding.registry import get_spec, language_mismatch
from retrievalbench.evalset.io import evalset_hash, load_questions
from retrievalbench.evalset.split import assign_splits
from retrievalbench.ingest import ingest_path
from retrievalbench.log import get_logger
from retrievalbench.metrics.evaluate import evaluate_question
from retrievalbench.models import Chunk, Document, Question, RankedChunk
from retrievalbench.retrieval import (
    Analyzer,
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    Reranker,
    Retriever,
)
from retrievalbench.retrieval.rerank import cross_encoder_scorer
from retrievalbench.runner.grid import Pipeline, expand_grid
from retrievalbench.runner.manifest import build_manifest
from retrievalbench.store.db import connect, transaction

log = get_logger("runner")

DB_NAME = "retrievalbench.sqlite"
# [CLS] and [SEP] (or <s> and </s>) take two positions of every transformer input.
SPECIAL_TOKENS = 2
EncoderFactory = Callable[[str, bool], Encoder]
Progress = Callable[[str], None]


class BudgetExceededError(RuntimeError):
    pass


def _default_encoder(name: str, allow_download: bool) -> Encoder:
    return make_encoder(get_spec(name), allow_download)


@dataclass
class Corpus:
    documents: list[Document]
    questions: list[Question]
    corpus_hash: str
    evalset_hash: str
    languages: Counter[str] = field(default_factory=Counter)


def load_corpus(config: RunConfig) -> Corpus:
    ingested = ingest_path(config.corpus)
    if not ingested.documents:
        raise ConfigError(f"no readable documents in {config.corpus}")
    docs = ingested.documents
    corpus_hash = hashlib.sha256("".join(sorted(d.doc_id for d in docs)).encode()).hexdigest()[:16]
    if not config.evalset.exists():
        raise ConfigError(
            f"evaluation set {config.evalset} does not exist; create it with "
            "`retrievalbench evalset import` or `retrievalbench evalset build`"
        )
    questions = assign_splits(load_questions(config.evalset), config.seed, config.test_fraction)
    known = {d.doc_id for d in docs}
    orphans = [q.question_id for q in questions if any(s.doc_id not in known for s in q.gold_spans)]
    if orphans:
        raise ConfigError(
            f"{len(orphans)} questions point at documents that are not in the corpus "
            f"(first: {orphans[0]}); was the evaluation set built from a different corpus?"
        )
    selected = [q for q in questions if config.split == "all" or q.split.value == config.split]
    return Corpus(
        documents=docs,
        questions=selected,
        corpus_hash=corpus_hash,
        evalset_hash=evalset_hash(questions),
        languages=Counter(d.language for d in docs),
    )


class Runner:
    def __init__(
        self,
        config: RunConfig,
        encoder_factory: EncoderFactory = _default_encoder,
        progress: Progress | None = None,
        counter: TokenCounter | None = None,
        after_pipeline: Callable[[Pipeline], None] | None = None,
    ) -> None:
        self.config = config
        self.conn = connect(config.workdir / DB_NAME)
        self._encoder_factory = encoder_factory
        self._progress = progress or (lambda message: log.info(message))
        self._counter = counter or default_counter()
        self._after_pipeline = after_pipeline
        self._encoders: dict[str, Encoder] = {}

    # -- run bookkeeping ------------------------------------------------------

    def _find_resumable(self) -> str | None:
        row = self.conn.execute(
            "SELECT run_id FROM runs WHERE status != 'complete' AND "
            "json_extract(manifest_json, '$.config_hash') = ? ORDER BY created_at DESC LIMIT 1",
            (self.config.config_hash(),),
        ).fetchone()
        return str(row["run_id"]) if row else None

    def _start_run(self, corpus: Corpus, resume: bool) -> str:
        if resume:
            run_id = self._find_resumable()
            if run_id:
                self._progress(f"resuming run {run_id}")
                return run_id
            self._progress("nothing to resume for this config; starting a new run")
        manifest = build_manifest(self.config, corpus.corpus_hash, corpus.evalset_hash)
        created = datetime.now(UTC).isoformat(timespec="microseconds")
        run_id = (
            datetime.now(UTC).strftime("%Y%m%d-%H%M%S-")
            + hashlib.sha256(created.encode()).hexdigest()[:6]
        )
        with transaction(self.conn):
            self.conn.execute(
                "INSERT INTO runs VALUES (?, ?, 'running', ?, ?)",
                (run_id, created, self.config.model_dump_json(), json.dumps(manifest)),
            )
        return run_id

    def _done(self, run_id: str) -> set[str]:
        rows = self.conn.execute("SELECT pipeline_hash FROM pipelines WHERE run_id = ?", (run_id,))
        return {str(r["pipeline_hash"]) for r in rows}

    # -- stages ---------------------------------------------------------------

    def _chunks(self, corpus: Corpus, pipeline: Pipeline) -> tuple[list[Chunk], int]:
        key = (corpus.corpus_hash, pipeline.chunker.config_hash())
        row = self.conn.execute(
            "SELECT chunks_json, dropped_empty FROM chunk_sets "
            "WHERE corpus_hash=? AND chunker_hash=?",
            key,
        ).fetchone()
        if row:
            chunks = [Chunk.model_validate(c) for c in json.loads(row["chunks_json"])]
            return chunks, int(row["dropped_empty"])
        result = chunk_corpus(corpus.documents, pipeline.chunker, self._counter)
        payload = json.dumps([c.model_dump(mode="json") for c in result.chunks])
        with transaction(self.conn):
            self.conn.execute(
                "INSERT OR REPLACE INTO chunk_sets VALUES (?, ?, ?, ?)",
                (*key, payload, result.dropped_empty),
            )
        return result.chunks, result.dropped_empty

    def _encoder(self, name: str) -> Encoder:
        if name not in self._encoders:
            self._encoders[name] = self._encoder_factory(name, self.config.allow_download)
        return self._encoders[name]

    def _check_budget(self, name: str, chunks: list[Chunk], corpus: Corpus) -> None:
        spec = get_spec(name)
        if spec.usd_per_million_tokens == 0:
            return
        chars = sum(len(c.text) for c in chunks) + sum(len(q.text) for q in corpus.questions)
        # ~4 characters per token for English; close enough for a spending cap.
        estimate = chars / 4 / 1_000_000 * spec.usd_per_million_tokens
        if estimate > self.config.budget_usd:
            raise BudgetExceededError(
                f"embedding with {name} would cost about ${estimate:.2f}, above budget_usd "
                f"${self.config.budget_usd:.2f}. Raise budget_usd in the config to allow it."
            )

    def _retriever(
        self, cfg: RetrieverConfig, chunks: list[Chunk], corpus: Corpus, stats: dict[str, Any]
    ) -> Retriever:
        retrievers: list[Retriever] = []
        index_bytes = 0
        if cfg.kind in ("bm25", "hybrid"):
            language = cfg.language
            if language == "auto":
                language = corpus.languages.most_common(1)[0][0]
            bm25 = BM25Retriever(chunks, Analyzer(language, cfg.fold_accents, cfg.stopwords))
            retrievers.append(bm25)
            index_bytes += bm25.index_bytes
        if cfg.kind in ("dense", "hybrid"):
            assert cfg.embedder is not None  # enforced by RetrieverConfig
            spec = get_spec(cfg.embedder)
            mismatch = language_mismatch(spec, set(corpus.languages))
            if mismatch:
                warning = (
                    f"{spec.display or spec.name} was not trained on these document "
                    f"languages: {', '.join(sorted(mismatch))}. Expect weaker results."
                )
                stats["warnings"].append(warning)
                log.warning(warning)
            self._check_budget(cfg.embedder, chunks, corpus)
            encoder = self._encoder(cfg.embedder)
            embedder = Embedder(spec, encoder, self.conn)
            own_count = getattr(encoder, "count_tokens", None)
            counter = _CallableCounter(own_count) if own_count else self._counter
            # The prefix and the model's special tokens share the same input window.
            reserved = counter.count(spec.passage_prefix) + SPECIAL_TOKENS
            length = check_max_length(
                chunks, spec.max_tokens - reserved, counter, self.config.max_length_policy
            )
            if length.over_limit:
                stats["warnings"].append(length.message(spec.display or spec.name))
            stats["chunks_over_model_limit"] = length.over_limit
            dense = DenseRetriever(chunks, embedder)
            stats["embed_seconds"] = round(dense.embed_seconds, 3)
            stats["embedded_texts"] = embedder.encoded_texts
            retrievers.append(dense)
            index_bytes += dense.index_bytes
            stats["embedding_cost_usd"] = round(embedder.estimated_cost_usd(), 4)
        stats["index_bytes"] = index_bytes
        retriever: Retriever = (
            retrievers[0] if len(retrievers) == 1 else HybridRetriever(retrievers)
        )
        if cfg.rerank:
            score, count = cross_encoder_scorer(cfg.rerank, cfg.rerank_max_tokens)
            retriever = Reranker(retriever, chunks, score, count, cfg.rerank_max_tokens)
        return retriever

    def _run_pipeline(self, run_id: str, corpus: Corpus, pipeline: Pipeline) -> None:
        stats: dict[str, Any] = {"warnings": []}
        chunks, dropped = self._chunks(corpus, pipeline)
        stats["chunks"] = len(chunks)
        stats["dropped_empty_chunks"] = dropped
        stats["chunks_per_document"] = round(len(chunks) / len(corpus.documents), 2)

        started = time.perf_counter()
        retriever = self._retriever(pipeline.retriever, chunks, corpus, stats)
        build = time.perf_counter() - started - stats.get("embed_seconds", 0.0)
        stats["index_build_seconds"] = round(max(build, 0.0), 3)

        max_k = max(self.config.top_k)
        rankings: list[list[RankedChunk]] = []
        latencies: list[float] = []
        for question in corpus.questions:
            t0 = time.perf_counter()
            rankings.append(retriever.search([question.text], max_k)[0])
            latencies.append((time.perf_counter() - t0) * 1000)
        if isinstance(retriever, Reranker):
            stats["rerank_truncated_pairs"] = retriever.stats.truncated
        stats["latency_ms_p50"] = (
            round(float(np.percentile(latencies, 50)), 3) if latencies else 0.0
        )
        stats["latency_ms_p95"] = (
            round(float(np.percentile(latencies, 95)), 3) if latencies else 0.0
        )
        self._store(run_id, corpus, pipeline, rankings, latencies, stats)

    def _store(
        self,
        run_id: str,
        corpus: Corpus,
        pipeline: Pipeline,
        rankings: list[list[RankedChunk]],
        latencies: list[float],
        stats: dict[str, Any],
    ) -> None:
        h = pipeline.pipeline_hash
        ranking_rows = []
        result_rows = []
        for question, ranked, latency in zip(corpus.questions, rankings, latencies, strict=True):
            ranking_rows.append(
                (
                    run_id,
                    h,
                    question.question_id,
                    json.dumps([r.model_dump(mode="json") for r in ranked]),
                    latency,
                )
            )
            for k in sorted(set(self.config.top_k)):
                r = evaluate_question(question, ranked, k, self.config.min_overlap)
                s = r.scores
                result_rows.append(
                    (
                        run_id,
                        h,
                        k,
                        r.question_id,
                        r.question_type,
                        json.dumps(r.doc_ids),
                        s.hit,
                        s.recall,
                        s.precision,
                        s.mrr,
                        s.ndcg,
                        s.first_hit_rank,
                        s.evidence_covered,
                        s.evidence_total,
                        s.credited_positions,
                        json.dumps([sorted(m) for m in r.matches]),
                    )
                )
        # One transaction per pipeline: it is either fully stored or not at all.
        with transaction(self.conn):
            self.conn.executemany(
                "INSERT OR REPLACE INTO rankings VALUES (?,?,?,?,?)", ranking_rows
            )
            self.conn.executemany(
                f"INSERT OR REPLACE INTO question_results VALUES ({','.join('?' * 16)})",
                result_rows,
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO pipelines VALUES (?, ?, ?, ?, ?)",
                (run_id, h, pipeline.label, json.dumps(pipeline.to_json()), json.dumps(stats)),
            )

    # -- entry point ----------------------------------------------------------

    def run(self, resume: bool = False) -> str:
        corpus = load_corpus(self.config)
        if not corpus.questions:
            raise ConfigError(
                f"no questions in the {self.config.split!r} split; add questions or set "
                "`split: all` in the config"
            )
        run_id = self._start_run(corpus, resume)
        done = self._done(run_id)
        pipelines = expand_grid(self.config)
        for number, pipeline in enumerate(pipelines, start=1):
            if pipeline.pipeline_hash in done:
                self._progress(f"[{number}/{len(pipelines)}] {pipeline.label}: already done")
                continue
            self._progress(f"[{number}/{len(pipelines)}] {pipeline.label}")
            self._run_pipeline(run_id, corpus, pipeline)
            if self._after_pipeline:
                self._after_pipeline(pipeline)
        with transaction(self.conn):
            self.conn.execute("UPDATE runs SET status='complete' WHERE run_id=?", (run_id,))
        return run_id


class _CallableCounter:
    """Adapts an encoder's own token counter to the TokenCounter interface."""

    def __init__(self, count: Callable[[str], int]) -> None:
        self._count = count

    def count(self, text: str) -> int:
        return self._count(text)

    def char_spans(self, text: str) -> list[tuple[int, int]]:
        raise NotImplementedError("only counting is needed for length checks")


def open_db(config: RunConfig) -> sqlite3.Connection:
    return connect(config.workdir / DB_NAME)
