import { get, type Comparison } from "../api";
import { difference } from "../charts";
import { href, navigate, runDetail, runs } from "../context";
import { h, percent, points, rate, setupName, signed } from "../dom";
import { friendlyDate } from "./run";
import { empty, failure, loading } from "../states";

const METRICS: [string, string][] = [
  ["hit", "Answer found"],
  ["mrr", "Ranking quality (MRR)"],
  ["ndcg", "nDCG"],
  ["recall", "Recall"],
  ["precision", "Precision"],
];
const RATE_METRICS = new Set(["hit", "recall", "precision"]);

export async function compareView(root: HTMLElement, params: URLSearchParams): Promise<void> {
  document.title = "Compare · RetrievalBench";
  const list = await runs();
  if (!list.length) {
    root.replaceChildren(h("h1", {}, "Compare"), empty("Nothing to compare yet", "Finish a run first, then pick two pipelines here.", { label: "Go to runs", href: href("/runs") }));
    return;
  }
  // Setups of one run at a time; a separate picker chooses the run.
  const complete = list.filter((r) => r.status === "complete");
  const runId = params.get("run") ?? params.get("a")?.split(":")[0] ?? (complete[0] ?? list[0]).run_id;
  const detail = await runDetail(runId);
  const ranked = [...detail.pipelines].sort((x, y) => y.metrics.hit.mean - x.metrics.hit.mean);
  const options = ranked.map((p) => ({ ref: `${runId}:${p.pipeline_hash.slice(0, 8)}`, label: `${p.retriever_name} · ${p.chunker_name}` }));
  if (options.length < 2) {
    root.replaceChildren(h("h1", {}, "Compare"), empty("Only one pipeline stored", "A comparison needs two pipelines. Add a chunker or retriever to the config and run again."));
    return;
  }
  // Default: the best setup against the runner-up, the comparison people usually want.
  const a = params.get("a") ?? options[1].ref;
  const b = params.get("b") ?? options[0].ref;
  const k = Number(params.get("k") ?? 5);
  const metric = params.get("metric") ?? "hit";

  const select = (id: string, label: string, value: string, items: { value: string; label: string }[]) =>
    h(
      "label",
      { class: "field" },
      h("span", {}, label),
      h(
        "select",
        { id, onchange: (event: Event) => update({ [id]: (event.target as HTMLSelectElement).value }) },
        ...items.map((i) => {
          const opt = h("option", { value: i.value }, i.label);
          opt.selected = i.value === value;
          return opt;
        }),
      ),
    );

  function update(change: Record<string, string>): void {
    if (change.run) {
      navigate("/compare", { run: change.run, k, metric });
      return;
    }
    navigate("/compare", { run: runId, a, b, k, metric, ...change });
  }

  const pipelineItems = options.map((o) => ({ value: o.ref, label: o.label }));
  const ks = detail.ks;
  const result = h("div", {}, loading("comparison"));
  root.replaceChildren(
    h("h1", {}, "Compare"),
    h("p", { class: "lead" }, "Is one setup really better than another, or is the difference just luck? Pick two and see how big the difference is, with the range it could plausibly be in."),
    h(
      "section",
      { class: "card controls" },
      list.length > 1 ? select("run", "Run", runId, list.map((r) => ({ value: r.run_id, label: friendlyDate(r.created_at) }))) : "",
      select("a", "Setup A", a, pipelineItems),
      select("b", "Setup B", b, pipelineItems),
      select("k", "Results looked at", String(k), ks.map((v) => ({ value: String(v), label: `top ${v}` }))),
      select("metric", "Measure", metric, METRICS.map(([value, label]) => ({ value, label }))),
    ),
    result,
  );

  const load = async () => {
    result.replaceChildren(loading("comparison"));
    try {
      const c = await get<Comparison>("/api/compare", { a, b, k, metric });
      const slot = h("div", { class: "chart" });
      const d = c.difference;
      const isRate = RATE_METRICS.has(metric);
      const fmt = isRate ? points : signed;
      const name = METRICS.find(([value]) => value === metric)?.[1] ?? metric;
      const verdict =
        d.low > 0
          ? "B is better, and the whole range is above zero, so this is very unlikely to be luck."
          : d.high < 0
            ? "A is better, and the whole range is below zero, so this is very unlikely to be luck."
            : "The range includes zero, so on these questions the two setups cannot be told apart.";
      const headline = isRate
        ? `B answers ${(Math.abs(d.mean) * 100).toFixed(1)} percentage points ${d.mean >= 0 ? "more" : "fewer"} questions than A`
        : `${name}: B minus A = ${signed(d.mean)}`;
      result.replaceChildren(
        h(
          "section",
          { class: "card" },
          h("h2", {}, headline),
          h("p", { class: "lead" }, `${verdict} Range: ${fmt(d.low)} to ${fmt(d.high)}, from ${d.n.toLocaleString()} questions both setups answered.`),
          slot,
          h("p", { class: "small muted" }, `Technical detail: B was not better in ${isRate ? percent(c.share_not_better) : rate(c.share_not_better)} of 10,000 bootstrap resamples.`),
          c.only_a || c.only_b ? h("div", { class: "notice", role: "note" }, `${c.only_a} questions only in A and ${c.only_b} only in B were left out.`) : "",
          d.n < 200 ? h("div", { class: "notice", role: "note" }, `Only ${d.n} paired questions; small differences are mostly noise.`) : "",
          h(
            "dl",
            { class: "pair" },
            h("div", {}, h("dt", {}, "Setup A"), h("dd", {}, setupName(c.a))),
            h("div", {}, h("dt", {}, "Setup B"), h("dd", {}, setupName(c.b))),
          ),
        ),
      );
      slot.append(difference(d, name, Math.max(480, Math.min(1100, slot.clientWidth || 900)), isRate));
    } catch (error) {
      result.replaceChildren(failure((error as Error).message, () => void load()));
    }
  };
  await load();
}
