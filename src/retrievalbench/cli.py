"""Command-line interface.

Exit codes: 0 success, 1 user error (bad config or input), 2 environment error
(missing model, key or dependency), 3 internal error. Errors print what happened
and what to do next; stack traces only with --debug.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Any, NoReturn, cast

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from retrievalbench.config import ConfigError, RunConfig, load_config
from retrievalbench.embedding.backends import SetupError
from retrievalbench.log import configure, redact
from retrievalbench.runner.results import NotFoundError

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Benchmark RAG retrieval.")
evalset_app = typer.Typer(no_args_is_help=True, help="Build, import and review evaluation sets.")
cache_app = typer.Typer(no_args_is_help=True, help="Manage the local cache.")
app.add_typer(evalset_app, name="evalset")
app.add_typer(cache_app, name="cache")

console = Console()
err = Console(stderr=True)

EXIT_USER, EXIT_ENV, EXIT_INTERNAL = 1, 2, 3
_state = {"debug": False}

STARTER_CONFIG = """\
# RetrievalBench configuration. Relative paths are relative to this file.
corpus: docs/                    # folder of .txt, .md, .html (or .pdf with the pdf extra)
evalset: .retrievalbench/evalset.jsonl
workdir: .retrievalbench
seed: 13
split: test                      # headline numbers use test; tune on dev
top_k: [1, 3, 5, 10]

chunkers:
  - {kind: fixed_tokens, size: 128, overlap: 16}
  - {kind: sentence, max_tokens: 256}
  - {kind: recursive, size: 256}

retrievers:
  - {kind: bm25}
  - {kind: dense, embedder: minilm}
  - {kind: hybrid, embedder: minilm}
"""


def _fail(code: int, message: str) -> NoReturn:
    err.print(f"[bold red]error:[/] {redact(message)}")
    raise typer.Exit(code)


@app.callback()
def _main(
    debug: Annotated[bool, typer.Option("--debug", help="Show stack traces.")] = False,
    log_level: Annotated[str, typer.Option(help="DEBUG, INFO, WARNING or ERROR.")] = "WARNING",
) -> None:
    _state["debug"] = debug
    configure("DEBUG" if debug else log_level)


def _config(path: Path) -> RunConfig:
    return load_config(path)


@app.command()
def init(
    path: Annotated[Path, typer.Argument()] = Path("config.yaml"),
    force: bool = False,
) -> None:
    """Write a starter config.yaml."""
    if path.exists() and not force:
        _fail(EXIT_USER, f"{path} already exists; pass --force to overwrite it")
    path.write_text(STARTER_CONFIG, encoding="utf-8")
    console.print(f"Wrote {path}. Point `corpus` at your documents, then import questions.")


@app.command()
def ingest(
    path: Path,
    lang: Annotated[str, typer.Option(help="es, en or auto")] = "auto",
) -> None:
    """Read documents and report what would be benchmarked."""
    from retrievalbench.ingest import ingest_path

    if not path.exists():
        _fail(EXIT_USER, f"{path} does not exist")
    result = ingest_path(path, language=lang)
    languages: dict[str, int] = {}
    for doc in result.documents:
        languages[doc.language] = languages.get(doc.language, 0) + 1
    console.print(f"{len(result.documents)} documents, languages: {languages}")
    for skipped in result.skipped:
        console.print(f"  skipped {skipped.path}: {skipped.reason}")
    for dup in result.duplicate_documents:
        console.print(f"  duplicate {dup.path} (same content as {dup.duplicate_of})")
    if result.duplicate_passages:
        console.print(
            f"{len(result.duplicate_passages)} passages appear in more than one place; "
            "questions about them should list every location (E2)."
        )
    for path_str, warnings in result.warnings.items():
        for warning in warnings:
            console.print(f"  warning {path_str}: {warning}")


@evalset_app.command("import")
def evalset_import(
    file: Path,
    corpus: Annotated[Path, typer.Option(help="Folder the questions refer to.")],
    out: Annotated[Path, typer.Option()] = Path(".retrievalbench/evalset.jsonl"),
) -> None:
    """Import questions from JSONL or CSV rows of question, doc, answer_quote."""
    from retrievalbench.evalset import import_questions, save_questions
    from retrievalbench.ingest import ingest_path

    if not file.exists():
        _fail(EXIT_USER, f"{file} does not exist")
    report = import_questions(file, ingest_path(corpus).documents)
    save_questions(out, report.imported)
    console.print(f"Imported {len(report.imported)} questions into {out}.")
    if report.unlocated:
        console.print(f"{len(report.unlocated)} rows were skipped:")
        for line in report.unlocated[:20]:
            console.print(f"  {line}")


@evalset_app.command("build")
def evalset_build(
    corpus: Annotated[Path, typer.Option(help="Folder of documents to write questions about.")],
    llm: Annotated[str, typer.Option(help="anthropic:<model>")] = "anthropic:claude-opus-5-5",
    n: Annotated[int, typer.Option(help="Questions to keep.")] = 300,
    budget_usd: Annotated[float, typer.Option(help="Hard spending cap.")] = 5.0,
    max_overlap: Annotated[float, typer.Option(help="Reject questions above this overlap.")] = 0.6,
    effort: Annotated[str, typer.Option(help="low, medium, high, xhigh or max")] = "low",
    seed: int = 13,
    out: Annotated[Path, typer.Option()] = Path(".retrievalbench/evalset.jsonl"),
    workdir: Annotated[Path, typer.Option()] = Path(".retrievalbench"),
    dry_run: Annotated[bool, typer.Option(help="Only estimate the cost.")] = False,
) -> None:
    """Generate synthetic questions with an LLM, validated and filtered."""
    from retrievalbench.evalset import load_questions, save_questions
    from retrievalbench.evalset.generate import estimate_cost, generate_questions, to_json
    from retrievalbench.evalset.llm import CachedLLM, ClaudeLLM, Effort, Spending, parse_provider
    from retrievalbench.ingest import ingest_path
    from retrievalbench.store.db import connect

    _, model = parse_provider(llm)
    documents = ingest_path(corpus).documents
    if not documents:
        _fail(EXIT_USER, f"no readable documents in {corpus}")
    spending = Spending(model, budget_usd)
    expected, worst = estimate_cost(documents, n, spending, seed)
    console.print(
        f"Estimated cost for {n} questions with {model}: about ${expected:.2f} "
        f"(at most ${worst:.2f}); budget ${budget_usd:.2f}."
    )
    if dry_run:
        return
    if effort not in ("low", "medium", "high", "xhigh", "max"):
        _fail(EXIT_USER, "--effort must be low, medium, high, xhigh or max")
    client = ClaudeLLM(model, cast("Effort", effort))
    cached = CachedLLM(client, connect(workdir / "llm-cache.sqlite"), spending)
    report = generate_questions(
        documents, cached, n, seed, max_overlap, progress=lambda m: console.print(m)
    )
    existing = load_questions(out) if out.exists() else []
    known = {q.question_id for q in existing}
    save_questions(out, existing + [q for q in report.accepted if q.question_id not in known])
    console.print(to_json(report))
    console.print(
        f"Saved {len(report.accepted)} questions to {out}. Review a sample with "
        f"`retrievalbench evalset review --sample 50 --evalset {out}`."
    )
    if report.stopped_by_budget:
        console.print(f"[yellow]warning:[/] {report.stopped_by_budget}")


@evalset_app.command("review")
def evalset_review(
    corpus: Annotated[Path, typer.Option()],
    evalset: Annotated[Path, typer.Option()] = Path(".retrievalbench/evalset.jsonl"),
    sample: int = 50,
    seed: int = 13,
) -> None:
    """Accept, reject or edit a random sample of synthetic questions."""
    from retrievalbench.evalset import load_questions, save_questions
    from retrievalbench.evalset.review import review
    from retrievalbench.ingest import ingest_path

    questions = load_questions(evalset)
    result = review(
        questions,
        ingest_path(corpus).documents,
        sample,
        seed,
        ask=console.input,
        show=console.print,
    )
    save_questions(evalset, result.questions)
    reviewed = result.accepted + result.rejected + result.edited
    rate = result.rejected / reviewed if reviewed else 0.0
    console.print(
        f"Accepted {result.accepted}, edited {result.edited}, rejected {result.rejected}, "
        f"skipped {result.skipped}. Rejection rate in this sample: {rate:.3f}."
    )


@app.command()
def run(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("config.yaml"),
    resume: Annotated[bool, typer.Option(help="Continue the last unfinished run.")] = False,
    split: Annotated[str | None, typer.Option(help="dev, test or all")] = None,
) -> None:
    """Run every chunker x retriever pipeline in the config."""
    from retrievalbench.runner import Runner

    cfg = _config(config)
    if split:
        if split not in ("dev", "test", "all"):
            _fail(EXIT_USER, "--split must be dev, test or all")
        cfg = cfg.model_copy(update={"split": split})
    runner = Runner(cfg, progress=lambda m: console.print(m))
    run_id = runner.run(resume=resume)
    console.print(f"Run {run_id} complete.")
    _print_run(runner.conn, run_id, cfg)


def _fmt(est: Any) -> str:
    return f"{est.mean:.3f} [{est.low:.3f}, {est.high:.3f}]"


def _print_run(conn: Any, run_id: str, cfg: RunConfig, k: int | None = None) -> None:
    from retrievalbench.runner import results

    k = k or (5 if 5 in cfg.top_k else max(cfg.top_k))
    table = Table(title=f"Run {run_id}, k={k}, 95% bootstrap intervals")
    table.add_column("pipeline")
    for name in ("Hit", "Recall", "MRR", "nDCG"):
        table.add_column(f"{name}@{k}", justify="right")
    warnings: set[str] = set()
    for info in results.pipelines(conn, run_id):
        summary = results.summarize_pipeline(conn, info, k, cfg.seed, cfg.bootstrap_resamples)
        m = summary.metrics
        table.add_row(
            info.label, _fmt(m["hit"]), _fmt(m["recall"]), _fmt(m["mrr"]), _fmt(m["ndcg"])
        )
        warnings.update(summary.warnings)
    console.print(table)
    for warning in sorted(warnings):
        console.print(f"[yellow]warning:[/] {warning}")


@app.command()
def runs(config: Annotated[Path, typer.Option("--config", "-c")] = Path("config.yaml")) -> None:
    """List stored runs."""
    from retrievalbench.runner import open_db
    from retrievalbench.runner.results import list_runs

    table = Table()
    for col in ("run", "created", "status", "pipelines"):
        table.add_column(col)
    for r in list_runs(open_db(_config(config))):
        table.add_row(r["run_id"], r["created_at"][:19], r["status"], str(r["pipelines"]))
    console.print(table)


@app.command()
def compare(
    run_a: Annotated[str, typer.Argument(help="RUN or RUN:PIPELINE")],
    run_b: Annotated[str, typer.Argument(help="RUN or RUN:PIPELINE")],
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("config.yaml"),
    k: int = 5,
    metric: str = "hit",
) -> None:
    """Paired bootstrap difference (B minus A) on shared questions."""
    from retrievalbench.metrics.stats import METRICS, sample_size_warning
    from retrievalbench.runner import open_db
    from retrievalbench.runner.results import compare as compare_pipelines
    from retrievalbench.runner.results import resolve_pipeline

    if metric not in METRICS:
        _fail(EXIT_USER, f"--metric must be one of {', '.join(METRICS)}")
    cfg = _config(config)
    conn = open_db(cfg)
    a, b = resolve_pipeline(conn, run_a), resolve_pipeline(conn, run_b)
    diff, only_a, only_b = compare_pipelines(
        conn, a, b, k, metric, cfg.seed, cfg.bootstrap_resamples
    )
    console.print(f"A: {a.label}\nB: {b.label}")
    console.print(
        f"{metric}@{k} difference (B - A): {diff.mean:+.3f}, 95% interval "
        f"[{diff.low:+.3f}, {diff.high:+.3f}] over {diff.n} paired questions"
    )
    if diff.low > 0 or diff.high < 0:
        console.print("The interval excludes 0: the difference is unlikely to be noise.")
    else:
        console.print("The interval includes 0: this sample cannot tell the two apart.")
    console.print(f"Share of resamples where B was not better: {diff.share_not_better:.3f}")
    if only_a or only_b:
        console.print(f"[yellow]warning:[/] {only_a} questions only in A, {only_b} only in B")
    warning = sample_size_warning(diff.n)
    if warning:
        console.print(f"[yellow]warning:[/] {warning}")


@app.command()
def report(
    run_id: Annotated[str, typer.Argument(help="Run id, or `latest`.")] = "latest",
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("config.yaml"),
    out: Annotated[Path, typer.Option()] = Path("report"),
    k: Annotated[int | None, typer.Option(help="Cutoff for the tables; default 5.")] = None,
) -> None:
    """Write report.html, results.csv and results.json for a run."""
    from retrievalbench.report.data import run_overview
    from retrievalbench.report.html import write_report
    from retrievalbench.runner import load_corpus, open_db
    from retrievalbench.runner.results import latest_run_id

    cfg = _config(config)
    conn = open_db(cfg)
    run_id = latest_run_id(conn) if run_id == "latest" else run_id
    try:
        questions = {
            q.question_id: q for q in load_corpus(cfg.model_copy(update={"split": "all"})).questions
        }
    except (ConfigError, OSError):
        questions = {}
    overview = run_overview(conn, run_id, cfg.seed, cfg.bootstrap_resamples, k, questions)
    for path in write_report(overview, out):
        console.print(f"Wrote {path}")


@app.command()
def serve(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("config.yaml"),
    port: int = 8765,
) -> None:
    """Open the local dashboard. It listens on 127.0.0.1 only."""
    try:
        import uvicorn

        from retrievalbench.server.app import create_app
    except ImportError as exc:
        raise SetupError("the dashboard needs `uv sync --extra dashboard`") from exc

    cfg = _config(config)
    console.print(f"Dashboard at http://127.0.0.1:{port} (Ctrl+C stops it)")
    # Never 0.0.0.0: results and document text stay on this machine (O9).
    uvicorn.run(create_app(cfg), host="127.0.0.1", port=port, log_level="warning")


@app.command("app")
def desktop_app(
    project: Annotated[
        Path | None, typer.Argument(help="Project folder or config file to open.")
    ] = None,
) -> None:
    """Open RetrievalBench in its own window (the desktop app)."""
    try:
        from retrievalbench.desktop import main as run_app
    except ImportError as exc:
        raise SetupError("the desktop app needs `uv sync --extra app --extra dashboard`") from exc
    run_app(project)


@app.command()
def doctor(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("config.yaml"),
    download: Annotated[bool, typer.Option(help="Download missing registry models.")] = False,
) -> None:
    """Check Python, packages, models, keys, disk and memory."""
    from retrievalbench.doctor import download_model, run_checks
    from retrievalbench.embedding.registry import REGISTRY

    workdir = _config(config).workdir if config.exists() else Path(".retrievalbench")
    if download:
        for spec in REGISTRY.values():
            if spec.provider == "local":
                console.print(f"downloading {spec.model_id}@{spec.revision[:8]}")
                download_model(spec)
    failed = False
    for check in run_checks(workdir):
        colour = {"ok": "green", "warn": "yellow", "fail": "red"}[check.status]
        console.print(f"[{colour}]{check.status:>4}[/]  {check.name}: {check.detail}")
        failed |= check.status == "fail"
    if failed:
        raise typer.Exit(EXIT_ENV)


@cache_app.command("clean")
def cache_clean(
    config: Annotated[Path, typer.Option("--config", "-c")] = Path("config.yaml"),
    everything: Annotated[
        bool, typer.Option("--all", help="Also delete runs and results, not only caches.")
    ] = False,
) -> None:
    """Delete cached embeddings and chunk sets (and with --all, stored runs)."""
    from retrievalbench.runner import open_db
    from retrievalbench.store.db import transaction

    conn = open_db(_config(config))
    tables = ["embeddings", "chunk_sets"]
    if everything:
        tables += ["question_results", "rankings", "pipelines", "runs"]
    with transaction(conn):
        for table in tables:
            conn.execute(f"DELETE FROM {table}")
    conn.execute("VACUUM")
    console.print(f"Cleared: {', '.join(tables)}.")


def main() -> None:
    from retrievalbench.runner.manifest import SecretInManifestError
    from retrievalbench.runner.run import BudgetExceededError

    try:
        # With standalone_mode=False, Click returns the code of a typer.Exit instead
        # of raising it, so it has to be passed on explicitly.
        code = app(standalone_mode=False)
        if isinstance(code, int) and code:
            sys.exit(code)
    except typer.Exit as exc:
        sys.exit(exc.exit_code)
    except (ConfigError, NotFoundError, BudgetExceededError, ValidationError, ValueError) as exc:
        if _state["debug"]:
            raise
        _fail_quietly(EXIT_USER, str(exc))
    except (SetupError, ImportError, SecretInManifestError, OSError) as exc:
        if _state["debug"]:
            raise
        _fail_quietly(EXIT_ENV, str(exc))
    except Exception as exc:
        if _state["debug"]:
            raise
        _fail_quietly(
            EXIT_INTERNAL,
            f"unexpected {type(exc).__name__}: {exc}. Re-run with --debug for the stack "
            "trace and include it in a bug report.",
        )


def _fail_quietly(code: int, message: str) -> NoReturn:
    err.print(f"[bold red]error:[/] {redact(message)}")
    sys.exit(code)


if __name__ == "__main__":
    main()
