import type { RunSummary } from "../api";
import { href, navigate, runs } from "../context";
import { h, percent } from "../dom";
import { empty } from "../states";
import { dataTable } from "../table";
import { friendlyDate } from "./run";

type Row = RunSummary & { best_hit?: number | null; best_name?: string | null; k?: number | null };

export async function runsView(root: HTMLElement): Promise<void> {
  const list = (await runs()) as Row[];
  document.title = "History · RetrievalBench";
  if (!list.length) {
    root.replaceChildren(
      h("h1", {}, "History"),
      empty("No runs yet", "Every time you run the benchmark, it is listed here so you can go back to earlier results.", { label: "Go to Home", href: href("/home") }),
    );
    return;
  }
  const table = dataTable<Row>(
    [
      { key: "date", label: "When", render: (r) => friendlyDate(r.created_at), sortValue: (r) => r.created_at },
      { key: "status", label: "Status", render: (r) => (r.status === "complete" ? "Finished" : "Not finished"), sortValue: (r) => r.status },
      { key: "setups", label: "Setups compared", numeric: true, render: (r) => String(r.pipelines), sortValue: (r) => r.pipelines },
      {
        key: "best",
        label: "Best result",
        render: (r) => (r.best_hit === undefined || r.best_hit === null ? "-" : h("span", {}, h("strong", {}, `${percent(r.best_hit)} answered`), ` in the top ${r.k}, by ${r.best_name ?? ""}`)),
        sortValue: (r) => r.best_hit ?? -1,
      },
    ],
    list,
    { caption: "Earlier runs", onOpen: (r) => navigate(`/runs/${r.run_id}`) },
  );
  root.replaceChildren(
    h("h1", {}, "History"),
    h("p", { class: "lead" }, `${list.length} run${list.length === 1 ? "" : "s"} of this project. Select one to see its results.`),
    h("section", { class: "card flush" }, table),
  );
}
