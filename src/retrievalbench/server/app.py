"""Local dashboard and app backend: a JSON API over the run database plus the
built frontend.

It binds to 127.0.0.1 and adds no CORS headers, so only pages served by itself on
this machine can read from it (O9). Actions that change something (opening a
project, starting a run) also need a per-session token sent in a custom header:
another website cannot read the token, and a cross-site request with a custom
header is blocked by the browser before it is sent. Every list is paginated on the
server (O10).
"""

from __future__ import annotations

import json
import secrets
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from retrievalbench.config import ConfigError, RunConfig
from retrievalbench.metrics.stats import METRICS
from retrievalbench.report.data import dataset_overview, plain_names
from retrievalbench.runner import results as res
from retrievalbench.runner.grid import expand_grid
from retrievalbench.server import projects
from retrievalbench.server.jobs import RunJob
from retrievalbench.server.workspace import Workspace

STATIC_DIR = Path(__file__).parent / "static"
MAX_PAGE = 200
CONTEXT_CHARS = 400
TOKEN_HEADER = "X-RB-Token"


def project_name(config_path: Path | None) -> str:
    """The folder name for config.yaml, otherwise the config file's own name."""
    if config_path is None:
        return "project"
    if config_path.name in projects.CONFIG_NAMES:
        return config_path.parent.name
    return config_path.stem


class OpenRequest(BaseModel):
    path: str


class RunRequest(BaseModel):
    resume: bool = True
    allow_download: bool = False


class State:
    def __init__(self, workspace: Workspace | None, settings: Path | None) -> None:
        self.workspace = workspace
        self.settings = settings
        self.token = secrets.token_urlsafe(32)
        self.job = RunJob(on_finish=self.refresh)

    def refresh(self) -> None:
        # New results invalidate every cached overview: start from a fresh workspace.
        if self.workspace:
            self.workspace = Workspace(self.workspace.config, self.workspace.config_path)

    def open(self, config: RunConfig, config_path: Path) -> None:
        if self.job.status.running:
            raise HTTPException(status_code=409, detail="Wait for the current run to finish.")
        self.workspace = Workspace(config, config_path)
        projects.remember_project(config_path, self.settings)

    def require(self) -> Workspace:
        if self.workspace is None:
            raise HTTPException(status_code=409, detail="No project is open yet.")
        return self.workspace


def create_app(
    config: RunConfig | None,
    static_dir: Path = STATIC_DIR,
    config_path: Path | None = None,
    settings: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="RetrievalBench", docs_url=None, redoc_url=None, openapi_url=None)
    state = State(Workspace(config, config_path) if config else None, settings)
    app.state.rb = state

    def check_token(x_rb_token: Annotated[str | None, Header()] = None) -> None:
        if not x_rb_token or not secrets.compare_digest(x_rb_token, state.token):
            raise HTTPException(status_code=403, detail="Missing or wrong session token.")

    def not_found(exc: res.NotFoundError) -> HTTPException:
        return HTTPException(status_code=404, detail=str(exc))

    def names(info: res.PipelineInfo) -> dict[str, str]:
        split_name, search_name = plain_names(info.config)
        return {"label": info.label, "chunker_name": split_name, "retriever_name": search_name}

    # -- project and runs (the app's Home screen) ------------------------------

    @app.get("/api/project")
    def project() -> dict[str, Any]:
        ws = state.workspace
        demo = projects.demo_source() is not None
        if ws is None:
            return {"open": False, "demo_available": demo, "run": state.job.status.as_dict()}
        cfg = ws.config
        with ws.db() as conn:
            runs = res.list_runs(conn)
        models = sorted({r.embedder for r in cfg.retrievers if r.embedder})
        from retrievalbench.doctor import model_is_cached
        from retrievalbench.embedding.registry import get_spec

        return {
            "open": True,
            "demo_available": demo,
            "config_path": str(ws.config_path) if ws.config_path else None,
            "name": project_name(ws.config_path),
            "corpus": str(cfg.corpus),
            "documents": len(ws.corpus[0]),
            "questions": len(ws.corpus[1]),
            "split": cfg.split,
            "setups": len(expand_grid(cfg)),
            "models": [
                {"name": get_spec(m).display or m, "ready": model_is_cached(get_spec(m))}
                for m in models
            ],
            "runs": len(runs),
            "complete_runs": sum(r["status"] == "complete" for r in runs),
            "run": state.job.status.as_dict(),
        }

    @app.post("/api/project/open", dependencies=[Depends(check_token)])
    def open_project(body: OpenRequest) -> dict[str, Any]:
        try:
            config, path = projects.open_project(Path(body.path))
        except (ConfigError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        state.open(config, path)
        return project()

    @app.post("/api/project/demo", dependencies=[Depends(check_token)])
    def open_demo() -> dict[str, Any]:
        try:
            path = projects.setup_demo()
            config, path = projects.open_project(path)
        except (ConfigError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        state.open(config, path)
        return project()

    @app.post("/api/run", dependencies=[Depends(check_token)])
    def start_run(body: RunRequest) -> dict[str, Any]:
        ws = state.require()
        config = ws.config.model_copy(update={"allow_download": body.allow_download})
        if not state.job.start(config, body.resume):
            raise HTTPException(status_code=409, detail="A run is already in progress.")
        return state.job.status.as_dict()

    @app.get("/api/run/status")
    def run_status() -> dict[str, Any]:
        return state.job.status.as_dict()

    # -- results ---------------------------------------------------------------

    @app.get("/api/runs")
    def runs() -> dict[str, Any]:
        if state.workspace is None:
            return {"items": []}
        ws = state.workspace
        items = []
        with ws.db() as conn:
            listed = res.list_runs(conn)
            configs = {
                row["run_id"]: json.loads(row["config_json"])
                for row in conn.execute("SELECT run_id, config_json FROM runs")
            }
            # Headline for the list: best plain Hit@5 (or the largest k stored).
            # Intervals are on the run page; here a mean is enough to choose a run.
            best = {
                row["run_id"]: dict(row)
                for row in conn.execute(
                    # The cutoff is chosen once per run in a CTE; a correlated subquery
                    # here would rescan question_results for every row.
                    "WITH ks AS (SELECT run_id, "
                    "  CASE WHEN SUM(k = 5) > 0 THEN 5 ELSE MAX(k) END AS k "
                    "  FROM (SELECT DISTINCT run_id, k FROM question_results) GROUP BY run_id) "
                    "SELECT q.run_id, q.k, p.label, p.config_json, AVG(q.hit) AS hit "
                    "FROM question_results q JOIN ks USING (run_id, k) "
                    "JOIN pipelines p USING (run_id, pipeline_hash) "
                    "GROUP BY q.run_id, q.pipeline_hash ORDER BY hit ASC"
                )
            }
        for r in listed:
            config_json = configs[r["run_id"]]
            top = best.get(r["run_id"], {})
            top_names = plain_names(json.loads(top["config_json"])) if top else ("", "")
            items.append(
                {
                    **{k: r[k] for k in ("run_id", "created_at", "status", "pipelines")},
                    "seed": config_json.get("seed"),
                    "split": config_json.get("split"),
                    "chunkers": len(config_json.get("chunkers", [])),
                    "retrievers": len(config_json.get("retrievers", [])),
                    "best_hit": top.get("hit"),
                    "best_label": top.get("label"),
                    "best_name": f"{top_names[1]}, {top_names[0].lower()}" if top else None,
                    "k": top.get("k"),
                }
            )
        return {"items": items}

    @app.get("/api/runs/{run_id}")
    def run_detail(run_id: str, k: int | None = None) -> dict[str, Any]:
        try:
            return state.require().overview(run_id, k)
        except res.NotFoundError as exc:
            raise not_found(exc) from None

    @app.get("/api/compare")
    def compare(
        a: str, b: str, k: int = 5, metric: Annotated[str, Query(pattern="^[a-z]+$")] = "hit"
    ) -> dict[str, Any]:
        if metric not in METRICS:
            raise HTTPException(status_code=422, detail=f"metric must be one of {METRICS}")
        ws = state.require()
        try:
            with ws.db() as conn:
                pa, pb = res.resolve_pipeline(conn, a), res.resolve_pipeline(conn, b)
                diff, only_a, only_b = res.compare(
                    conn, pa, pb, k, metric, ws.config.seed, ws.config.bootstrap_resamples
                )
        except res.NotFoundError as exc:
            raise not_found(exc) from None
        return {
            "a": {"ref": a, **names(pa)},
            "b": {"ref": b, **names(pb)},
            "k": k,
            "metric": metric,
            "difference": {"mean": diff.mean, "low": diff.low, "high": diff.high, "n": diff.n},
            "share_not_better": diff.share_not_better,
            "only_a": only_a,
            "only_b": only_b,
        }

    @app.get("/api/runs/{run_id}/questions")
    def questions(
        run_id: str,
        pipeline: str,
        k: int = 5,
        search: str = "",
        outcome: Annotated[str, Query(pattern="^(all|hit|miss)$")] = "all",
        qtype: str = "",
        sort: Annotated[str, Query(pattern="^-?(question_id|rank|mrr|type)$")] = "question_id",
        offset: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 50,
    ) -> dict[str, Any]:
        ws = state.require()
        try:
            with ws.db() as conn:
                info = res.resolve_pipeline(conn, f"{run_id}:{pipeline}")
                rows = res.question_results(conn, run_id, info.pipeline_hash, k)
        except res.NotFoundError as exc:
            raise not_found(exc) from None
        texts = {qid: q.text for qid, q in ws.corpus[1].items()}
        items: list[dict[str, Any]] = []
        needle = search.casefold()
        for r in rows:
            text = texts.get(r.question_id, "")
            if needle and needle not in text.casefold() and needle not in r.question_id:
                continue
            if outcome == "hit" and not r.scores.hit:
                continue
            if outcome == "miss" and r.scores.hit:
                continue
            if qtype and r.question_type != qtype:
                continue
            items.append(
                {
                    "question_id": r.question_id,
                    "text": text,
                    "type": r.question_type,
                    "hit": r.scores.hit,
                    "mrr": r.scores.mrr,
                    "recall": r.scores.recall,
                    "rank": r.scores.first_hit_rank,
                }
            )
        key = sort.lstrip("-")
        missing_rank = float(k + 1)  # misses sort after every real rank

        def sort_key(item: dict[str, Any]) -> tuple[float, str]:
            if key in ("rank", "mrr"):
                value = item[key]
                return (missing_rank if value is None else float(value), item["question_id"])
            return (0.0, str(item[key]))

        items.sort(key=sort_key, reverse=sort.startswith("-"))
        return {
            "total": len(items),
            "offset": offset,
            "limit": limit,
            "items": items[offset : offset + limit],
        }

    @app.get("/api/runs/{run_id}/questions/{question_id}")
    def question_detail(run_id: str, question_id: str, pipeline: str, k: int = 5) -> dict[str, Any]:
        ws = state.require()
        try:
            with ws.db() as conn:
                info = res.resolve_pipeline(conn, f"{run_id}:{pipeline}")
                row = conn.execute(
                    "SELECT ranked_json FROM rankings "
                    "WHERE run_id=? AND pipeline_hash=? AND question_id=?",
                    (run_id, info.pipeline_hash, question_id),
                ).fetchone()
                result = next(
                    (
                        r
                        for r in res.question_results(conn, run_id, info.pipeline_hash, k)
                        if r.question_id == question_id
                    ),
                    None,
                )
        except res.NotFoundError as exc:
            raise not_found(exc) from None
        docs, qs = ws.corpus
        question = qs.get(question_id)
        if question is None or row is None:
            raise HTTPException(status_code=404, detail=f"no question {question_id!r} in this run")
        matches = result.matches if result else ()
        gold = []
        for span in question.gold_spans:
            doc = docs.get(span.doc_id)
            text = doc.text if doc else ""
            lo, hi = max(0, span.start - CONTEXT_CHARS), min(len(text), span.end + CONTEXT_CHARS)
            gold.append(
                {
                    "doc_id": span.doc_id,
                    "source_path": doc.source_path if doc else "",
                    "evidence": span.evidence,
                    "before": text[lo : span.start],
                    "span": text[span.start : span.end],
                    "after": text[span.end : hi],
                }
            )
        retrieved = []
        for item in json.loads(row["ranked_json"])[:k]:
            doc = docs.get(item["doc_id"])
            position = item["rank"] - 1
            retrieved.append(
                {
                    **item,
                    "source_path": doc.source_path if doc else "",
                    "text": doc.text[item["start"] : item["end"]] if doc else "",
                    "matches": sorted(matches[position]) if position < len(matches) else [],
                }
            )
        return {
            "question_id": question_id,
            "text": question.text,
            "type": question.question_type.value,
            "origin": question.origin.value,
            "lexical_overlap": question.lexical_overlap,
            "pipeline": info.label,
            **{f"pipeline_{key}": value for key, value in names(info).items()},
            "k": k,
            "scores": None
            if result is None
            else {m: getattr(result.scores, m) for m in METRICS}
            | {"first_hit_rank": result.scores.first_hit_rank},
            "gold": gold,
            "retrieved": retrieved,
        }

    @app.get("/api/dataset")
    def dataset() -> dict[str, Any]:
        docs, qs = state.require().corpus
        return dataset_overview(list(docs.values()), list(qs.values()))

    @app.get("/api/doctor")
    def doctor() -> dict[str, Any]:
        from retrievalbench.doctor import run_checks

        workdir = state.workspace.config.workdir if state.workspace else projects.data_dir()
        return {"checks": [c.__dict__ for c in run_checks(workdir)]}

    @app.get("/api/{rest:path}")
    def api_not_found(rest: str) -> None:
        raise HTTPException(status_code=404, detail="unknown API path")

    if static_dir.exists():
        index_html = (static_dir / "index.html").read_text(encoding="utf-8")
        # The token is placed in the page this server sends. Other sites cannot read
        # it because the server adds no CORS headers.
        page = index_html.replace(
            "<head>", f'<head>\n    <meta name="rb-token" content="{state.token}" />', 1
        )
        # StaticFiles resolves paths inside its directory and refuses anything that
        # escapes it, so "../" requests cannot read other files (O9).
        app.mount("/assets", StaticFiles(directory=static_dir / "assets"), name="assets")

        @app.get("/favicon.svg", include_in_schema=False)
        def favicon() -> FileResponse:
            return FileResponse(static_dir / "favicon.svg")

        @app.get("/", include_in_schema=False)
        def root() -> HTMLResponse:
            return HTMLResponse(page, headers={"Cache-Control": "no-store"})

    return app
