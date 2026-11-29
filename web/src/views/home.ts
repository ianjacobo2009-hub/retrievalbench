// Home: which project is open, open another or the demo, and run the benchmark.
import { desktop, get, post, type ProjectInfo, type RunStatus } from "../api";
import { forget, href } from "../context";
import { h } from "../dom";
import { failure } from "../states";

let poller = 0;

export async function homeView(root: HTMLElement): Promise<void> {
  document.title = "Home · RetrievalBench";
  window.clearInterval(poller);
  const project = await get<ProjectInfo>("/api/project");
  const message = h("div", { role: "status", "aria-live": "polite" });

  const act = async (work: () => Promise<unknown>) => {
    message.replaceChildren();
    try {
      await work();
      forget();
      await homeView(root);
    } catch (error) {
      message.replaceChildren(h("div", { class: "notice", role: "alert" }, (error as Error).message));
    }
  };

  const openProject = async () => {
    const bridge = desktop();
    const path = bridge ? await bridge.pick_folder() : window.prompt("Path of a project folder or its config.yaml");
    if (path) await act(() => post("/api/project/open", { path }));
  };
  const openDemo = () => act(() => post("/api/project/demo"));

  const actions = h(
    "div",
    { class: "actions" },
    h("button", { type: "button", class: "button primary", onclick: () => void openProject() }, project.open ? "Open another project…" : "Open a project…"),
    project.demo_available ? h("button", { type: "button", class: "button", onclick: () => void openDemo() }, "Open the demo") : "",
  );

  if (!project.open) {
    root.replaceChildren(
      h("h1", {}, "Welcome to RetrievalBench"),
      h(
        "p",
        { class: "lead" },
        "RetrievalBench tests how well different search setups find the right passage in your documents, so you can choose the one that answers the most questions.",
      ),
      h(
        "section",
        { class: "card" },
        h("h2", {}, "Get started"),
        h(
          "ol",
          { class: "steps" },
          h("li", {}, h("strong", {}, "Try the demo"), " to see real results right away: 16 Wikipedia articles and 2,428 questions."),
          h("li", {}, h("strong", {}, "Or open a project:"), " a folder with your documents and a config.yaml. Make one with ", h("code", {}, "retrievalbench init"), "."),
        ),
        actions,
        message,
      ),
    );
    return;
  }

  const status = project.run;
  const progress = h("div", { class: "progress-area" });
  const resume = h("input", { type: "checkbox", id: "resume" });
  resume.checked = true;
  const download = h("input", { type: "checkbox", id: "download" });
  const missing = (project.models ?? []).filter((m) => !m.ready);
  download.checked = missing.length > 0;

  const runButton = h(
    "button",
    {
      type: "button",
      class: "button primary large",
      onclick: () =>
        void act(async () => {
          await post<RunStatus>("/api/run", { resume: resume.checked, allow_download: download.checked });
        }),
    },
    project.complete_runs ? "Run the benchmark again" : "Run the benchmark",
  );

  root.replaceChildren(
    h("h1", {}, /demo/i.test(project.name ?? "") ? "Demo project" : `Project: ${project.name}`),
    h("p", { class: "subtitle" }, project.config_path ?? ""),
    h(
      "dl",
      { class: "stats" },
      ...[
        ["Documents", project.documents],
        ["Questions", project.questions],
        ["Setups to compare", project.setups],
        ["Finished runs", project.complete_runs],
      ].map(([label, value]) => h("div", { class: "stat" }, h("dt", {}, String(label)), h("dd", {}, value === undefined ? "-" : Number(value).toLocaleString()))),
    ),
    project.complete_runs
      ? h("section", { class: "card highlight" }, h("p", {}, "Results are ready. ", h("a", { href: href("/run") }, "See the results"), " or ", h("a", { href: href("/questions") }, "look at single questions"), "."))
      : "",
    h(
      "section",
      { class: "card" },
      h("h2", {}, "Run the benchmark"),
      h(
        "p",
        { class: "muted" },
        `Tests ${project.setups} setups on the ${project.split} questions. Keyword search takes seconds; setups with AI models take longer the first time (about 20 minutes for the demo on a laptop), then results are reused.`,
      ),
      missing.length
        ? h("p", {}, `Not downloaded yet: ${missing.map((m) => m.name).join(", ")}. They are downloaded once (about 0.7 GB for all three) if you allow it below.`)
        : "",
      h("label", { class: "toggle", for: "download" }, download, "Allow downloading AI models that are missing"),
      h("br"),
      h("label", { class: "toggle", for: "resume" }, resume, "Continue an unfinished run instead of starting over"),
      h("div", { class: "actions" }, runButton),
      progress,
      message,
    ),
    h("section", { class: "card" }, h("h2", {}, "Projects"), actions),
  );

  const render = (s: RunStatus) => {
    runButton.toggleAttribute("disabled", s.running);
    if (s.running) {
      const share = s.total ? s.done / s.total : 0;
      progress.replaceChildren(
        h("p", {}, `Running: setup ${Math.min(s.done + 1, s.total || 1)} of ${s.total || "?"}. ${s.current}`),
        h("div", { class: "bar big", role: "progressbar", "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": Math.round(share * 100) }, h("span", { style: `width:${(share * 100).toFixed(1)}%` })),
        h("p", { class: "small muted" }, "You can keep using the app; the results update when the run finishes."),
      );
    } else if (s.error) {
      progress.replaceChildren(failure(`The run stopped: ${s.error}`, () => void homeView(root)));
    } else if (s.run_id) {
      progress.replaceChildren(h("div", { class: "notice ok", role: "status" }, "The run finished. ", h("a", { href: href("/run") }, "See the results"), "."));
    } else {
      progress.replaceChildren();
    }
  };
  render(status);
  if (status.running) startPolling(root, render);
  runButton.addEventListener("click", () => startPolling(root, render));
}

function startPolling(root: HTMLElement, render: (s: RunStatus) => void): void {
  window.clearInterval(poller);
  poller = window.setInterval(async () => {
    if (!root.isConnected || !location.hash.startsWith("#/home")) {
      window.clearInterval(poller);
      return;
    }
    const s = await get<RunStatus>("/api/run/status");
    render(s);
    if (!s.running) {
      window.clearInterval(poller);
      forget();
    }
  }, 1000);
}
