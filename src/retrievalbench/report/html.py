"""Write a self-contained HTML report plus results.csv and results.json.

The HTML embeds its CSS and fonts, so it opens offline, can be attached to an
email, and prints to PDF cleanly.
"""

from __future__ import annotations

import base64
import csv
import io
import json
from html import escape
from pathlib import Path
from typing import Any

from retrievalbench.report.charts import dot_whisker, rate_by_k
from retrievalbench.report.data import summary_rows
from retrievalbench.store.db import atomic_write_text

HERE = Path(__file__).parent
FONTS = (
    ("IBM Plex Sans", 400, "ibm-plex-sans-latin-400-normal.woff2"),
    ("IBM Plex Sans", 500, "ibm-plex-sans-latin-500-normal.woff2"),
    ("IBM Plex Sans", 600, "ibm-plex-sans-latin-600-normal.woff2"),
    ("IBM Plex Mono", 400, "ibm-plex-mono-latin-400-normal.woff2"),
    ("IBM Plex Mono", 500, "ibm-plex-mono-latin-500-normal.woff2"),
)
METRIC_NAMES = {
    "hit": "Hit",
    "recall": "Recall",
    "precision": "Precision",
    "mrr": "MRR",
    "ndcg": "nDCG",
}

REPORT_CSS = """
body { padding: var(--space-6) var(--space-4); }
main { max-width: 1200px; margin: 0 auto; }
header { margin-bottom: var(--space-5); }
section { margin-bottom: var(--space-6); }
.meta { display: flex; flex-wrap: wrap; gap: var(--space-2) var(--space-5); }
.meta div { display: flex; flex-direction: column; }
.meta dt { font-size: 12px; color: var(--text-muted); }
.meta dd { margin: 0; font-family: var(--font-mono); font-variant-numeric: tabular-nums; }
.scroll { overflow-x: auto; }
.ci { color: var(--text-muted); font-size: 12px; }
.best { font-weight: 600; }
footer { color: var(--text-muted); font-size: 12px; border-top: 1px solid var(--border); padding-top: var(--space-3); }
"""


def _font_faces() -> str:
    faces = []
    for family, weight, name in FONTS:
        data = base64.b64encode((HERE / "fonts" / name).read_bytes()).decode("ascii")
        faces.append(
            f'@font-face {{ font-family: "{family}"; font-weight: {weight}; font-style: normal; '
            f"font-display: swap; src: url(data:font/woff2;base64,{data}) format('woff2'); }}"
        )
    return "\n".join(faces)


def _name(p: dict[str, Any]) -> str:
    return f"{p['retriever_name']} · {p['chunker_name']}"


def _setup(p: dict[str, Any]) -> str:
    """Two lines: how it searches, then how the documents are split."""
    return (
        f"{escape(p['retriever_name'])}<br>"
        f'<span class="muted small">{escape(p["chunker_name"])}</span>'
    )


def _cell(e: dict[str, float], best: bool = False) -> str:
    cls = "num best" if best else "num"
    return (
        f'<td class="{cls}">{e["mean"]:.3f}<br>'
        f'<span class="ci">[{e["low"]:.3f}, {e["high"]:.3f}]</span></td>'
    )


def _bytes(n: int | None) -> str:
    if not n:
        return "-"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n = int(n / 1024)
    return f"{n} TB"


def render_html(overview: dict[str, Any]) -> str:
    k = overview["k"]
    pipelines = sorted(overview["pipelines"], key=lambda p: -p["metrics"]["hit"]["mean"])
    best_hit = pipelines[0]["metrics"]["hit"]["mean"] if pipelines else 0
    n = overview["n_questions"]
    manifest = overview["manifest"]

    head_cells = "".join(
        f'<th class="num" scope="col">{METRIC_NAMES[m]}@{k}</th>' for m in overview["metrics"]
    )
    body_rows = []
    for p in pipelines:
        s = p["stats"]
        cells = "".join(
            _cell(p["metrics"][m], m == "hit" and p["metrics"][m]["mean"] == best_hit)
            for m in overview["metrics"]
        )
        median = p["median_first_hit_rank"]
        body_rows.append(
            f'<tr><th scope="row" style="font-weight:400">{_setup(p)}</th>{cells}'
            f'<td class="num">{median if median is not None else f"&gt; {k}"}</td>'
            f'<td class="num">{s.get("chunks", "-")}</td>'
            f'<td class="num">{s.get("latency_ms_p50", 0):.1f}</td>'
            f'<td class="num">{s.get("latency_ms_p95", 0):.1f}</td>'
            f'<td class="num">{_bytes(s.get("index_bytes"))}</td></tr>'
        )

    types = sorted({t for p in pipelines for t in p["by_type"]})
    type_rows = []
    for p in pipelines:
        cells = "".join(
            _cell(p["by_type"][t]["hit"]) if t in p["by_type"] else '<td class="num">-</td>'
            for t in types
        )
        type_rows.append(
            f'<tr><th scope="row" style="font-weight:400">{_setup(p)}</th>{cells}</tr>'
        )
    type_counts = {
        t: next((p["by_type"][t]["hit"]["n"] for p in pipelines if t in p["by_type"]), 0)
        for t in types
    }

    overlap_section = ""
    if any(p["by_overlap"] for p in pipelines):
        buckets = sorted({b for p in pipelines for b in p["by_overlap"]})
        rows = "".join(
            f'<tr><th scope="row" style="font-weight:400">{_setup(p)}</th>'
            + "".join(
                _cell(p["by_overlap"][b]) if b in p["by_overlap"] else '<td class="num">-</td>'
                for b in buckets
            )
            + "</tr>"
            for p in pipelines
        )
        overlap_section = (
            '<section class="card"><h2>Hit by lexical overlap</h2>'
            '<p class="muted">Share of each question\'s words that also appear in its evidence. '
            "If a configuration only does well on high-overlap questions, it is mostly matching words.</p>"
            '<div class="scroll"><table class="data"><thead><tr><th scope="col">Pipeline</th>'
            + "".join(f'<th class="num" scope="col">{b}</th>' for b in buckets)
            + f"</tr></thead><tbody>{rows}</tbody></table></div></section>"
        )

    best = pipelines[0] if pipelines else None
    headline = ""
    if best:
        misses = round(n * (1 - best["metrics"]["hit"]["mean"]))
        headline = (
            f"<p>Best setup: <strong>{escape(_name(best))}</strong>. "
            f"{misses} of {n} questions had no relevant chunk in its top {k}.</p>"
        )

    chart_rows = [{"label": _name(p), "estimate": p["metrics"]["hit"]} for p in pipelines]
    curve_series = [
        {"label": _name(p), "points": [c["hit"] for c in p["curve"]]} for p in pipelines[:8]
    ]
    warnings = "".join(
        f'<div class="notice" role="note">{escape(w)}</div>' for w in overview["warnings"]
    )
    models = (
        ", ".join(
            f"{escape(name)} ({escape(m['model_id'])}@{escape(m['revision'][:8])})"
            for name, m in manifest.get("models", {}).items()
        )
        or "none"
    )
    packages = ", ".join(
        f"{escape(k_)} {escape(v)}" for k_, v in sorted(manifest.get("packages", {}).items())
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RetrievalBench report {escape(overview["run_id"])}</title>
<link rel="icon" href="data:image/svg+xml,{escape(FAVICON)}">
<style>
{_font_faces()}
{(HERE / "theme.css").read_text(encoding="utf-8")}
{REPORT_CSS}
</style>
</head>
<body>
<main>
<header>
<h1>Retrieval benchmark</h1>
<dl class="meta">
<div><dt>Run</dt><dd>{escape(overview["run_id"])}</dd></div>
<div><dt>Questions</dt><dd>{n}</dd></div>
<div><dt>Split</dt><dd>{escape(str(overview["config"].get("split")))}</dd></div>
<div><dt>Seed</dt><dd>{manifest.get("seed")}</dd></div>
<div><dt>Cutoff</dt><dd>k = {k}</dd></div>
<div><dt>Created</dt><dd>{escape(overview["created_at"][:19].replace("T", " "))} UTC</dd></div>
</dl>
</header>
{warnings}
<section class="card">
<h2>Results at k = {k}</h2>
{headline}
<div class="scroll">
<table class="data">
<thead><tr><th scope="col">Setup (how it searches, how documents are split)</th>{head_cells}
<th class="num" scope="col">Median rank</th><th class="num" scope="col">Chunks</th>
<th class="num" scope="col">p50 ms</th><th class="num" scope="col">p95 ms</th><th class="num" scope="col">Index</th></tr></thead>
<tbody>{"".join(body_rows)}</tbody>
</table>
</div>
<p class="small muted">Each cell is a macro-average over questions with its 95% bootstrap interval
({overview["config"].get("bootstrap_resamples", 10000):,} resamples). Median rank counts a miss as worse than any rank.</p>
</section>
<section class="card">
<h2>Hit@{k} by pipeline</h2>
{dot_whisker(chart_rows, f"Hit@{k}")}
</section>
<section class="card">
<h2>Hit@k as k grows</h2>
<p class="muted">The eight best pipelines at k = {k}. Vertical bars are 95% intervals.</p>
{rate_by_k(curve_series, overview["ks"], "Hit@k")}
</section>
<section class="card">
<h2>Hit@{k} by question type</h2>
<p class="muted">Questions per type: {", ".join(f"{escape(t)} {c}" for t, c in type_counts.items())}.</p>
<div class="scroll"><table class="data"><thead><tr><th scope="col">Pipeline</th>
{"".join(f'<th class="num" scope="col">{escape(t)}</th>' for t in types)}</tr></thead>
<tbody>{"".join(type_rows)}</tbody></table></div>
</section>
{overlap_section}
<section class="card">
<h2>How these numbers are made</h2>
<p>A retrieved chunk counts as a hit when it overlaps a gold answer span by at least half of the span
or half of the chunk. Gold spans are character offsets in the original documents, so every chunker is
scored against the same labels. Full definitions are in docs/methodology.md.</p>
<dl class="meta">
<div><dt>Corpus hash</dt><dd>{escape(str(manifest.get("corpus_hash")))}</dd></div>
<div><dt>Question set hash</dt><dd>{escape(str(manifest.get("evalset_hash")))}</dd></div>
<div><dt>Config hash</dt><dd>{escape(str(manifest.get("config_hash")))}</dd></div>
<div><dt>Git commit</dt><dd>{escape(str(manifest.get("git_sha") or "not in a git checkout")[:12])}</dd></div>
</dl>
<p class="small muted">Models: {models}. Packages: {packages}. Python {escape(str(manifest.get("python")))}.</p>
</section>
<footer>RetrievalBench {escape(str(manifest.get("retrievalbench_version")))}. Results apply to this corpus and question set only.</footer>
</main>
</body>
</html>
"""


FAVICON = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'>"
    "<rect width='16' height='16' rx='3' fill='%231F4E79'/>"
    "<path d='M4 11V5M8 11V3M12 11V7' stroke='white' stroke-width='2'/></svg>"
)


def write_report(overview: dict[str, Any], out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    rows = summary_rows(overview)
    buffer = io.StringIO()
    if rows:
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    html_path, csv_path, json_path = out / "report.html", out / "results.csv", out / "results.json"
    atomic_write_text(html_path, render_html(overview))
    atomic_write_text(csv_path, buffer.getvalue())
    atomic_write_text(json_path, json.dumps(overview, indent=2, sort_keys=True, default=str))
    return [html_path, csv_path, json_path]
