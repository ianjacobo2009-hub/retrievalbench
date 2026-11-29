// Small DOM helpers. All text goes through textContent: questions and documents
// come from user files and are never parsed as HTML.

type Child = Node | string | number | null | undefined | false;
type Attrs = Record<string, string | number | boolean | EventListener | undefined>;

export function h<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  attrs: Attrs = {},
  ...children: Child[]
): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === false) continue;
    if (key.startsWith("on") && typeof value === "function") {
      el.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (key === "class") {
      el.className = String(value);
    } else {
      el.setAttribute(key, value === true ? "" : String(value));
    }
  }
  append(el, children);
  return el;
}

export function append(el: Element, children: Child[]): void {
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

export function replace(el: Element, ...children: Child[]): void {
  el.replaceChildren();
  append(el, children);
}

// Rates always show three decimals, the same everywhere.
export function rate(value: number): string {
  return value.toFixed(3);
}

export function signed(value: number): string {
  return (value >= 0 ? "+" : "") + value.toFixed(3);
}

export function bytes(n: number | undefined | null): string {
  if (!n) return "-";
  const units = ["B", "KB", "MB", "GB"];
  let value = n;
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return `${value.toFixed(value < 10 && unit > 0 ? 1 : 0)} ${units[unit]}`;
}

// Rates are shown as percentages with one decimal: "96.6%" reads faster than 0.966.
export function percent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

export function points(value: number): string {
  return `${value >= 0 ? "+" : ""}${(value * 100).toFixed(1)} points`;
}

export function interval(e: { mean: number; low: number; high: number }, asPercent = true): HTMLElement {
  const f = asPercent ? percent : rate;
  return h(
    "span",
    { class: "estimate" },
    h("strong", {}, f(e.mean)),
    h("span", { class: "ci" }, `${f(e.low)} to ${f(e.high)}`),
  );
}

export function setupName(p: { chunker_name: string; retriever_name: string }): HTMLElement {
  return h("span", { class: "setup" }, h("span", { class: "search" }, p.retriever_name), h("span", { class: "split" }, p.chunker_name));
}
