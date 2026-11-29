import "@fontsource/ibm-plex-sans/latin-400.css";
import "@fontsource/ibm-plex-sans/latin-500.css";
import "@fontsource/ibm-plex-sans/latin-600.css";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "@fontsource/ibm-plex-mono/latin-500.css";
import "../../src/retrievalbench/report/theme.css";
import "./styles.css";

import { h } from "./dom";
import { failure, loading } from "./states";
import { compareView } from "./views/compare";
import { datasetView, settingsView } from "./views/dataset";
import { homeView } from "./views/home";
import { questionsView } from "./views/questions";
import { runView } from "./views/run";
import { runsView } from "./views/runs";

const NAV = [
  ["/home", "Home"],
  ["/run", "Results"],
  ["/compare", "Compare"],
  ["/questions", "Questions"],
  ["/dataset", "Dataset"],
  ["/runs", "History"],
  ["/settings", "Settings"],
] as const;

try {
  const saved = localStorage.getItem("rb-theme");
  if (saved === "light" || saved === "dark") document.documentElement.dataset.theme = saved;
} catch {
  // no storage: follow the system theme
}

const main = h("main", { id: "main", tabindex: -1 });
const navLinks = NAV.map(([path, label]) => h("a", { href: `#${path}` }, label));
const app = document.getElementById("app");
app?.replaceChildren(
  h("a", { href: "#main", class: "skip" }, "Skip to content"),
  h(
    "div",
    { class: "layout" },
    h("nav", { class: "sidebar", "aria-label": "Sections" }, h("p", { class: "brand" }, "RetrievalBench"), ...navLinks),
    main,
  ),
);

async function render(): Promise<void> {
  const [path, query = ""] = (location.hash.slice(1) || "/home").split("?");
  const params = new URLSearchParams(query);
  const parts = path.split("/").filter(Boolean);
  const section = parts[0] === "runs" && parts[1] ? "/run" : `/${parts[0] ?? "home"}`;
  for (const link of navLinks) {
    const active = link.getAttribute("href") === `#${section}`;
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  const label = NAV.find(([p]) => p === section)?.[1] ?? "page";
  main.replaceChildren(loading(label.toLowerCase()));
  try {
    if (section === "/home") await homeView(main);
    else if (section === "/runs") await runsView(main);
    else if (section === "/run") await runView(main, parts[1], params);
    else if (section === "/compare") await compareView(main, params);
    else if (section === "/questions") await questionsView(main, params);
    else if (section === "/dataset") await datasetView(main);
    else if (section === "/settings") await settingsView(main);
    else main.replaceChildren(h("h1", {}, "Page not found"), h("p", {}, h("a", { href: "#/home" }, "Go to Home")));
  } catch (error) {
    main.replaceChildren(failure((error as Error).message, () => void render()));
  }
}

window.addEventListener("hashchange", () => {
  // Keyboard and screen-reader users land at the new content, not the old link.
  void render().then(() => main.focus({ preventScroll: true }));
});
void render();
