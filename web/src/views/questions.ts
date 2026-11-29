import { get, type QuestionDetail, type QuestionPage, type QuestionRow } from "../api";
import { href, latestRunId, navigate, runDetail } from "../context";
import { h, rate } from "../dom";
import { empty, failure, loading } from "../states";
import { dataTable } from "../table";

const PAGE = 50;

export async function questionsView(root: HTMLElement, params: URLSearchParams): Promise<void> {
  document.title = "Questions · RetrievalBench";
  const runId = params.get("run") ?? (await latestRunId());
  if (!runId) {
    root.replaceChildren(h("h1", {}, "Questions"), empty("No runs yet", "Questions appear here once a run has scored them.", { label: "Go to runs", href: href("/runs") }));
    return;
  }
  const run = await runDetail(runId);
  if (!run.pipelines.length) {
    root.replaceChildren(h("h1", {}, "Questions"), empty("No finished pipelines", "Resume the run with `retrievalbench run --resume`."));
    return;
  }
  const pipeline = params.get("pipeline") ?? [...run.pipelines].sort((a, b) => b.metrics.hit.mean - a.metrics.hit.mean)[0].pipeline_hash.slice(0, 8);
  const state = {
    run: runId,
    pipeline,
    k: Number(params.get("k") ?? run.k),
    search: params.get("search") ?? "",
    outcome: params.get("outcome") ?? "all",
    qtype: params.get("qtype") ?? "",
    sort: params.get("sort") ?? "question_id",
    offset: Number(params.get("offset") ?? 0),
    open: params.get("open") ?? "",
  };
  const go = (change: Partial<typeof state>) => navigate("/questions", { ...state, offset: 0, ...change });

  const types = [...new Set(run.pipelines.flatMap((p) => Object.keys(p.by_type)))].sort();
  const searchBox = h("input", { type: "search", value: state.search, placeholder: "Words in the question or its id", "aria-label": "Search questions" });
  let timer = 0;
  searchBox.addEventListener("input", () => {
    window.clearTimeout(timer);
    timer = window.setTimeout(() => go({ search: searchBox.value }), 300);
  });
  const select = (label: string, value: string, items: [string, string][], onChange: (v: string) => void) => {
    const el = h("select", { onchange: (e: Event) => onChange((e.target as HTMLSelectElement).value) }, ...items.map(([v, l]) => {
      const o = h("option", { value: v }, l);
      o.selected = v === value;
      return o;
    }));
    return h("label", { class: "field" }, h("span", {}, label), el);
  };

  const listSlot = h("div", {}, loading("questions"));
  const detailSlot = h("div", { class: "detail" });
  root.replaceChildren(
    h("h1", {}, "Questions"),
    h("p", { class: "lead" }, "Every test question, and whether the chosen setup found its answer. Select one to see the correct passage and what the search returned."),
    h(
      "section",
      { class: "card controls" },
      select("Setup", state.pipeline, [...run.pipelines].sort((a, b) => b.metrics.hit.mean - a.metrics.hit.mean).map((p) => [p.pipeline_hash.slice(0, 8), `${p.retriever_name} · ${p.chunker_name}`]), (v) => go({ pipeline: v, open: "" })),
      select("Results looked at", String(state.k), run.ks.map((v) => [String(v), `top ${v}`]), (v) => go({ k: Number(v) })),
      select("Show", state.outcome, [["all", "All questions"], ["hit", "Answer found"], ["miss", "Answer missed"]], (v) => go({ outcome: v })),
      select("Kind", state.qtype, [["", "All kinds"], ...types.map((t) => [t, t] as [string, string])], (v) => go({ qtype: v })),
      h("label", { class: "field grow" }, h("span", {}, "Search"), searchBox),
    ),
    h("div", { class: "split" }, listSlot, detailSlot),
  );

  const loadList = async () => {
    listSlot.replaceChildren(loading("questions"));
    try {
      const page = await get<QuestionPage>(`/api/runs/${encodeURIComponent(state.run)}/questions`, {
        pipeline: state.pipeline, k: state.k, search: state.search, outcome: state.outcome, qtype: state.qtype, sort: state.sort, offset: state.offset, limit: PAGE,
      });
      if (!page.total) {
        listSlot.replaceChildren(empty("No questions match", "Clear the search, or set Show and Kind back to all."));
        return;
      }
      const table = dataTable<QuestionRow>(
        [
          { key: "question_id", label: "Question", render: (q) => h("span", {}, q.text || q.question_id), sortValue: (q) => q.question_id },
          { key: "type", label: "Kind", render: (q) => q.type, sortValue: (q) => q.type },
          { key: "outcome", label: "Answer", render: (q) => h("span", { class: `chip ${q.hit ? "hit" : "miss"}` }, q.hit ? "found" : "missed") },
          { key: "rank", label: "Position", numeric: true, render: (q) => (q.rank === null ? "not in top " + state.k : `#${q.rank}`), sortValue: (q) => q.rank ?? 1e9 },
        ],
        page.items,
        {
          caption: "Questions and their retrieval outcome",
          sort: { key: state.sort.replace("-", ""), descending: state.sort.startsWith("-") },
          onSort: (key, descending) => go({ sort: `${descending ? "-" : ""}${key}`, offset: state.offset }),
          onOpen: (q) => go({ open: q.question_id, offset: state.offset }),
        },
      );
      const last = Math.min(page.offset + page.limit, page.total);
      listSlot.replaceChildren(
        h("section", { class: "card flush" }, table),
        h(
          "nav",
          { class: "pager", "aria-label": "Pages" },
          h("span", { class: "muted" }, `${page.offset + 1} to ${last} of ${page.total}`),
          h("button", { type: "button", class: "button", disabled: page.offset === 0, onclick: () => go({ offset: Math.max(0, page.offset - PAGE) }) }, "Previous"),
          h("button", { type: "button", class: "button", disabled: last >= page.total, onclick: () => go({ offset: page.offset + PAGE }) }, "Next"),
        ),
      );
    } catch (error) {
      listSlot.replaceChildren(failure((error as Error).message, () => void loadList()));
    }
  };

  const loadDetail = async () => {
    if (!state.open) {
      detailSlot.replaceChildren(h("div", { class: "card muted" }, "Select a question to see the correct passage and what the search returned."));
      return;
    }
    detailSlot.replaceChildren(loading("question"));
    try {
      const q = await get<QuestionDetail>(`/api/runs/${encodeURIComponent(state.run)}/questions/${encodeURIComponent(state.open)}`, { pipeline: state.pipeline, k: state.k });
      detailSlot.replaceChildren(questionDetail(q));
    } catch (error) {
      detailSlot.replaceChildren(failure((error as Error).message, () => void loadDetail()));
    }
  };
  await Promise.all([loadList(), loadDetail()]);
}

function questionDetail(q: QuestionDetail): HTMLElement {
  const hit = q.scores?.hit ? "hit" : "miss";
  const hitText = q.scores?.hit ? "found" : "missed";
  return h(
    "section",
    { class: "card", "aria-label": "Question detail" },
    h("p", { class: "small muted" }, `${q.type} question · ${q.origin}${q.lexical_overlap === null ? "" : ` · word overlap ${rate(q.lexical_overlap)}`}`),
    h("h2", {}, q.text),
    h("p", {}, h("span", { class: `chip ${hit}` }, hitText), " ", q.scores?.first_hit_rank ? `The first correct result is #${q.scores.first_hit_rank}.` : `No correct passage in the top ${q.k} results.`),
    h("h3", {}, `Correct passage${q.gold.length === 1 ? "" : `s (${q.gold.length} places)`}`),
    ...q.gold.map((g) =>
      h("div", { class: "source" }, h("p", { class: "small muted" }, g.source_path), h("p", { class: "excerpt" }, "…", g.before, h("mark", { class: "gold" }, g.span), g.after, "…")),
    ),
    h("h3", {}, `What the search returned (top ${q.k})`),
    h(
      "ol",
      { class: "retrieved" },
      ...q.retrieved.map((r) =>
        h(
          "li",
          {},
          h("p", { class: "small" }, h("span", { class: `chip ${r.matches.length ? "hit" : "miss"}` }, r.matches.length ? "correct" : "not it"), ` #${r.rank} · ${r.source_path}`),
          h("p", { class: "excerpt" }, r.text),
        ),
      ),
    ),
  );
}
