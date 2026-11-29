// Loading, empty and error states. Every view uses these so none is ever blank (U6).
import { h } from "./dom";

export function loading(what: string): HTMLElement {
  return h(
    "div",
    { class: "state", role: "status", "aria-live": "polite", "data-state": "loading" },
    h("div", { class: "spinner", "aria-hidden": "true" }),
    h("p", {}, `Loading ${what}...`),
  );
}

export function empty(title: string, next: string, action?: { label: string; href: string }): HTMLElement {
  return h(
    "div",
    { class: "state", "data-state": "empty" },
    h("h2", {}, title),
    h("p", { class: "muted" }, next),
    action ? h("a", { href: action.href, class: "button" }, action.label) : null,
  );
}

export function failure(message: string, retry: () => void): HTMLElement {
  return h(
    "div",
    { class: "state error", role: "alert", "data-state": "error" },
    h("h2", {}, "Something went wrong"),
    h("p", {}, message),
    h("button", { type: "button", class: "button", onclick: () => retry() }, "Try again"),
  );
}
