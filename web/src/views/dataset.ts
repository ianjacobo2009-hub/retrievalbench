import { ApiError, get, type Check, type Dataset } from "../api";
import { href } from "../context";
import { h } from "../dom";
import { empty } from "../states";
import { dataTable } from "../table";

function counts(title: string, data: Record<string, number>): HTMLElement {
  const rows = Object.entries(data).sort((a, b) => b[1] - a[1]);
  return h(
    "section",
    { class: "card" },
    h("h3", {}, title),
    rows.length
      ? dataTable<[string, number]>(
          [
            { key: "name", label: "Value", render: (r) => r[0] || "none" },
            { key: "count", label: "Count", numeric: true, render: (r) => String(r[1]) },
          ],
          rows,
          { caption: title },
        )
      : h("p", { class: "muted" }, "None recorded."),
  );
}

export async function datasetView(root: HTMLElement): Promise<void> {
  document.title = "Dataset · RetrievalBench";
  let d: Dataset;
  try {
    d = await get<Dataset>("/api/dataset");
  } catch (error) {
    if (error instanceof ApiError && error.status === 409) {
      root.replaceChildren(h("h1", {}, "Dataset"), empty("No project is open", "Open a project or the demo on the Home screen.", { label: "Go to Home", href: href("/home") }));
      return;
    }
    throw error;
  }
  if (!d.documents) {
    root.replaceChildren(h("h1", {}, "Dataset"), empty("No documents found", "The project's document folder is empty, has moved, or has no readable files (.txt, .md, .html or .pdf)."));
    return;
  }
  const stat = (label: string, value: string | number) => h("div", { class: "stat" }, h("dt", {}, label), h("dd", {}, String(value)));
  root.replaceChildren(
    h("h1", {}, "Dataset"),
    h("p", { class: "lead" }, "The documents being searched and the test questions asked about them."),
    h(
      "dl",
      { class: "stats" },
      stat("Documents", d.documents),
      stat("Characters", d.characters.toLocaleString("en-US")),
      stat("Median document", `${d.median_document_chars.toLocaleString("en-US")} chars`),
      stat("Questions", d.questions),
      stat("Validated", d.validated),
      stat("Need several passages", d.multi_evidence),
      stat("Answer in several places", d.with_duplicate_locations),
    ),
    h(
      "div",
      { class: "grid" },
      counts("Questions by type", d.by_type),
      counts("Questions by split", d.by_split),
      counts("Questions by origin", d.by_origin),
      counts("Documents by language", d.languages),
      Object.keys(d.overlap_buckets).length ? counts("Word overlap of generated questions", d.overlap_buckets) : "",
      Object.keys(d.rejected).length ? counts("Generated questions thrown away", d.rejected) : "",
    ),
    h(
      "section",
      { class: "card flush" },
      dataTable(
        [
          { key: "path", label: "Document", render: (r: Dataset["documents_list"][number]) => h("span", { class: "mono" }, r.source_path), sortValue: (r) => r.source_path },
          { key: "lang", label: "Language", render: (r) => r.language, sortValue: (r) => r.language },
          { key: "chars", label: "Characters", numeric: true, render: (r) => r.characters.toLocaleString("en-US"), sortValue: (r) => r.characters },
        ],
        d.documents_list,
        { caption: "Documents in the corpus" },
      ),
    ),
  );
}

export async function settingsView(root: HTMLElement): Promise<void> {
  document.title = "Settings · RetrievalBench";
  const { checks } = await get<{ checks: Check[] }>("/api/doctor");
  const current = document.documentElement.dataset.theme ?? "system";
  const themeButtons = ["system", "light", "dark"].map((t) =>
    h("button", { type: "button", "aria-pressed": String(current === t), onclick: () => setTheme(t) }, t[0].toUpperCase() + t.slice(1)),
  );
  root.replaceChildren(
    h("h1", {}, "Settings"),
    h("section", { class: "card" }, h("h2", {}, "Appearance"), h("div", { class: "segmented", role: "group", "aria-label": "Theme" }, ...themeButtons)),
    h(
      "section",
      { class: "card flush" },
      h("h2", { class: "pad" }, "Is everything installed?"),
      dataTable<Check>(
        [
          { key: "status", label: "Status", render: (c) => h("span", { class: `chip ${c.status === "ok" ? "hit" : "miss"}` }, c.status === "ok" ? "ok" : c.status === "warn" ? "check" : "problem") },
          { key: "name", label: "Check", render: (c) => c.name },
          { key: "detail", label: "Detail", render: (c) => c.detail },
        ],
        checks,
        { caption: "Environment checks from retrievalbench doctor" },
      ),
    ),
  );
}

export function setTheme(theme: string): void {
  if (theme === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem("rb-theme", theme);
  } catch {
    // storage can be blocked; the choice then lasts for this page only
  }
  window.dispatchEvent(new HashChangeEvent("hashchange"));
}
