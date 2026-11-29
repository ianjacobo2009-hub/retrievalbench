import type { Pipeline, RunDetail } from "../api";
import { hitByK, metricIntervals } from "../charts";
import { href, latestRunId, navigate, runDetail } from "../context";
import { bytes, h, interval, percent, setupName } from "../dom";
import { empty } from "../states";
import { dataTable, type Column } from "../table";

function chartWidth(el: HTMLElement): number {
  return Math.max(900, Math.min(1150, el.clientWidth || 1000));
}

export function friendlyDate(iso: string): string {
  const date = new Date(iso.endsWith("Z") || iso.includes("+") ? iso : `${iso}Z`);
  return date.toLocaleString(undefined, { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
}

export async function runView(root: HTMLElement, runId: string | undefined, params: URLSearchParams): Promise<void> {
  const id = runId ?? (await latestRunId());
  if (!id) {
    root.replaceChildren(h("h1", {}, "Results"), empty("No results yet", "Run a benchmark first. In the app, use Run benchmark on the Home screen.", { label: "Go to Home", href: href("/home") }));
    return;
  }
  const k = params.get("k") ? Number(params.get("k")) : undefined;
  const showAll = params.get("all") === "1";
  const run = await runDetail(id, k);
  document.title = "Results · RetrievalBench";
  if (!run.pipelines.length) {
    root.replaceChildren(h("h1", {}, "Results"), empty("This run has no finished setups", "It was stopped early. Run it again to finish it."));
    return;
  }
  const pipelines = [...run.pipelines].sort((a, b) => b.metrics.hit.mean - a.metrics.hit.mean);
  const best = pipelines[0];
  const found = Math.round(run.n_questions * best.metrics.hit.mean);
  const config = run.config as { split?: string; seed?: number };

  const kPicker = h(
    "div",
    { class: "k-picker" },
    h("span", { id: "k-label" }, "Count a question as answered if the answer is in the top"),
    h(
      "div",
      { class: "segmented", role: "group", "aria-labelledby": "k-label" },
      ...run.ks.map((value) =>
        h("button", { type: "button", "aria-pressed": String(value === run.k), onclick: () => navigate(`/runs/${run.run_id}`, { k: value, all: showAll ? 1 : undefined }) }, `${value} result${value === 1 ? "" : "s"}`),
      ),
    ),
  );

  const columns: Column<Pipeline>[] = [
    { key: "rank", label: "#", render: (p) => String(pipelines.indexOf(p) + 1) },
    { key: "setup", label: "Setup (how it searches, how documents are split)", render: (p) => setupName(p), sortValue: (p) => p.retriever_name + p.chunker_name },
    {
      key: "hit",
      label: `Answer found in top ${run.k}`,
      numeric: true,
      render: (p) => h("div", {}, interval(p.metrics.hit), h("div", { class: "bar", "aria-hidden": "true" }, h("span", { style: `width:${(p.metrics.hit.mean * 100).toFixed(1)}%` }))),
      sortValue: (p) => p.metrics.hit.mean,
    },
    { key: "mrr", label: "Ranking quality (MRR)", numeric: true, render: (p) => interval(p.metrics.mrr, false), sortValue: (p) => p.metrics.mrr.mean },
    { key: "speed", label: "Time per question", numeric: true, render: (p) => `${Number(p.stats.latency_ms_p50 ?? 0).toFixed(1)} ms`, sortValue: (p) => Number(p.stats.latency_ms_p50 ?? 0) },
  ];
  if (showAll) {
    columns.push(
      { key: "ndcg", label: "nDCG", numeric: true, render: (p) => interval(p.metrics.ndcg, false), sortValue: (p) => p.metrics.ndcg.mean },
      { key: "recall", label: "Recall", numeric: true, render: (p) => interval(p.metrics.recall), sortValue: (p) => p.metrics.recall.mean },
      { key: "precision", label: "Precision", numeric: true, render: (p) => interval(p.metrics.precision), sortValue: (p) => p.metrics.precision.mean },
      { key: "chunks", label: "Chunks", numeric: true, render: (p) => String(p.stats.chunks ?? "-"), sortValue: (p) => Number(p.stats.chunks ?? 0) },
      { key: "index", label: "Index size", numeric: true, render: (p) => bytes(Number(p.stats.index_bytes ?? 0)), sortValue: (p) => Number(p.stats.index_bytes ?? 0) },
    );
  }
  const table = dataTable<Pipeline>(columns, pipelines, {
    caption: `Results for each setup with the top ${run.k} results`,
    sort: { key: "hit", descending: true },
    onOpen: (p) => navigate("/questions", { run: run.run_id, pipeline: p.pipeline_hash.slice(0, 8), k: run.k }),
  });
  const toggle = h("input", { type: "checkbox", id: "all-metrics", onchange: () => navigate(`/runs/${run.run_id}`, { k: run.k, all: showAll ? undefined : 1 }) });
  toggle.checked = showAll;

  const curveSlot = h("div", { class: "chart" });
  const intervalsSlot = h("div", { class: "chart" });
  root.replaceChildren(
    h("div", { class: "page-head" }, h("div", {}, h("h1", {}, "Results"), h("p", { class: "subtitle" }, `${friendlyDate(run.created_at)} · ${run.n_questions.toLocaleString()} ${config.split ?? ""} questions · ${pipelines.length} setups compared · seed ${config.seed ?? "-"}`))),
    h(
      "section",
      { class: "card highlight" },
      h("p", {}, "Best setup: ", h("strong", {}, `${best.retriever_name}, ${best.chunker_name.toLowerCase()}`), `. It finds the answer in its top ${run.k} results for ${percent(best.metrics.hit.mean)} of questions (${found.toLocaleString()} of ${run.n_questions.toLocaleString()}).`),
    ),
    guide(run.k),
    notes(run.warnings),
    h(
      "section",
      { class: "card" },
      h("div", { class: "page-head" }, h("h2", {}, "All setups"), kPicker),
      table,
      h("p", { class: "small muted" }, "Select a row to see its questions one by one. ", h("label", { class: "toggle", for: "all-metrics" }, toggle, "Show more numbers")),
    ),
    h("section", { class: "card" }, h("h2", {}, "How results change with more search results"), h("p", { class: "muted" }, "The eight best setups. Each point is the share of questions answered; the vertical line is its range."), curveSlot),
    h("section", { class: "card" }, h("h2", {}, `Answer found in top ${run.k}, every setup`), intervalsSlot),
    byTypeSection(run, pipelines),
    manifestSection(run),
  );
  curveSlot.append(hitByK(pipelines, chartWidth(curveSlot)));
  intervalsSlot.append(metricIntervals(pipelines, "hit", run.k, chartWidth(intervalsSlot)));
}

function guide(k: number): HTMLElement {
  return h(
    "details",
    { class: "info" },
    h("summary", {}, "How to read these numbers"),
    h(
      "dl",
      {},
      h("dt", {}, `Answer found in top ${k}`),
      h("dd", {}, `The share of questions where at least one of the first ${k} search results contains the correct passage. Higher is better.`),
      h("dt", {}, "Ranking quality (MRR)"),
      h("dd", {}, "How high the first correct result appears. 1.00 means it is always first; 0.50 means it is usually second."),
      h("dt", {}, "The range under each number"),
      h("dd", {}, "Where the true value most likely lies (95% confidence). When two setups have overlapping ranges, the difference may be luck; use Compare to check."),
      h("dt", {}, "Setup"),
      h("dd", {}, "Keyword search matches words; meaning search uses an AI model to match ideas; hybrid combines both. Documents are cut into chunks before searching, and the second line says how."),
    ),
  );
}

function notes(warnings: string[]): HTMLElement | string {
  if (!warnings.length) return "";
  return h(
    "details",
    { class: "info notes" },
    h("summary", {}, `Things to know (${warnings.length})`),
    h("ul", {}, ...warnings.map((w) => h("li", {}, w))),
  );
}

function byTypeSection(run: RunDetail, pipelines: Pipeline[]): HTMLElement {
  const types = [...new Set(pipelines.flatMap((p) => Object.keys(p.by_type)))].sort();
  const counts = types.map((t) => `${t} ${pipelines.find((p) => p.by_type[t])?.by_type[t].hit.n ?? 0}`).join(", ");
  const table = dataTable<Pipeline>(
    [
      { key: "setup", label: "Setup", render: (p) => setupName(p), sortValue: (p) => p.retriever_name + p.chunker_name },
      ...types.map((t) => ({ key: t, label: t, numeric: true, render: (p: Pipeline) => (p.by_type[t] ? interval(p.by_type[t].hit) : "-"), sortValue: (p: Pipeline) => p.by_type[t]?.hit.mean ?? -1 })),
    ],
    pipelines,
    { caption: `Answer found in top ${run.k}, by question type` },
  );
  return h(
    "section",
    { class: "card" },
    h("h2", {}, "By kind of question"),
    h("p", { class: "muted" }, `A good average can hide one kind of question a setup always misses. Questions per kind: ${counts}.`),
    table,
  );
}

function manifestSection(run: RunDetail): HTMLElement {
  const m = run.manifest as Record<string, unknown> & { models?: Record<string, { model_id: string; revision: string }>; packages?: Record<string, string> };
  const models = Object.entries(m.models ?? {}).map(([name, v]) => `${name} (${v.model_id}@${v.revision.slice(0, 8)})`).join(", ") || "none";
  return h(
    "details",
    { class: "info" },
    h("summary", {}, "Technical details for reproducing this run"),
    h(
      "dl",
      {},
      ...[
        ["Run id", run.run_id],
        ["Corpus hash", m.corpus_hash],
        ["Question set hash", m.evalset_hash],
        ["Config hash", m.config_hash],
        ["Git commit", String(m.git_sha ?? "not in a git checkout").slice(0, 12)],
        ["Models", models],
        ["Packages", Object.entries(m.packages ?? {}).map(([k, v]) => `${k} ${v}`).join(", ")],
      ].flatMap(([term, value]) => [h("dt", {}, String(term)), h("dd", { class: "mono" }, String(value ?? "-"))]),
    ),
  );
}
