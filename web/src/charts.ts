// Charts with Observable Plot. Rate axes always run from 0 to 1, intervals are
// always drawn, and series are told apart by marker shape and direct labels, not
// colour alone (U1, U3).
import * as Plot from "@observablehq/plot";
import type { Estimate, Pipeline } from "./api";

const SERIES = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"];
const SYMBOLS = ["circle", "square", "diamond", "triangle", "star", "cross", "plus", "times"] as const;
// Minimum vertical distance between end labels, in rate units (~14px at 340px tall).
const LABEL_GAP = 0.05;

function css(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// Plot labels its inner <g> groups, which ARIA does not allow without a role.
// Each chart becomes one image with a description of what it shows instead.
function accessible(chart: Element, description: string): Element {
  const svg = chart instanceof SVGSVGElement ? chart : chart.querySelector("svg");
  chart.querySelectorAll("g[aria-label]").forEach((g) => g.removeAttribute("aria-label"));
  svg?.setAttribute("role", "img");
  svg?.setAttribute("aria-label", description);
  return chart;
}

function baseOptions(width: number) {
  return {
    width,
    style: { background: "transparent", color: css("--text"), fontFamily: css("--font-sans"), fontSize: "13px" },
  };
}

function nameOf(p: Pipeline): string {
  return `${p.retriever_name} · ${p.chunker_name}`;
}

export function hitByK(pipelines: Pipeline[], width: number): Element {
  const top = pipelines.slice(0, 8);
  const points = top.flatMap((p, i) =>
    p.curve.map((c) => ({ label: nameOf(p), series: i, k: c.k, ...c.hit })),
  );
  const last = top.map((p, i) => ({ label: nameOf(p), series: i, ...p.curve[p.curve.length - 1].hit, k: p.curve[p.curve.length - 1].k }));
  // Direct labels at each line's end, pushed apart so they never overlap.
  const labels = [...last].sort((a, b) => b.mean - a.mean).map((d) => ({ ...d, labelY: d.mean }));
  for (let i = 1; i < labels.length; i += 1) {
    labels[i].labelY = Math.min(labels[i].labelY, labels[i - 1].labelY - LABEL_GAP);
  }
  const colour = (d: { series: number }) => (d.series === 7 ? css("--text") : SERIES[d.series]);
  const chart = Plot.plot({
    ...baseOptions(width),
    height: 340,
    // Room for the full pipeline labels at the end of each line.
    marginRight: 420,
    marginLeft: 48,
    x: { label: "Number of search results looked at", type: "point", padding: 0.3, labelAnchor: "center", labelArrow: "none" },
    y: { label: "Questions answered", domain: [0, 1], grid: true, tickFormat: ".0%" },
    marks: [
      Plot.ruleX(points, { x: "k", y1: "low", y2: "high", stroke: colour, strokeOpacity: 0.7 }),
      Plot.line(points, { x: "k", y: "mean", z: "label", stroke: colour, strokeWidth: 1.5 }),
      Plot.dot(points, {
        x: "k",
        y: "mean",
        symbol: (d: { series: number }) => SYMBOLS[d.series],
        fill: colour,
        r: 4,
        tip: { format: { series: false, low: ".3f", high: ".3f", mean: ".3f", n: false } },
        title: (d: Estimate & { label: string; k: number }) =>
          `${d.label}\nTop ${d.k}: ${(d.mean * 100).toFixed(1)}% (${(d.low * 100).toFixed(1)}% to ${(d.high * 100).toFixed(1)}%)`,
      }),
      Plot.text(labels, { x: "k", y: "labelY", text: "label", textAnchor: "start", dx: 14, fill: css("--text") }),
      Plot.dot(last, { x: "k", y: "mean", symbol: (d: { series: number }) => SYMBOLS[d.series], fill: colour, r: 4 }),
    ],
  });
  return accessible(chart, `Hit@k for k = ${top[0]?.curve.map((c) => c.k).join(", ")}, for the ${top.length} best pipelines, with 95% intervals.`);
}

export function metricIntervals(pipelines: Pipeline[], metric: string, k: number, width: number): Element {
  const rows = pipelines.map((p) => ({ label: nameOf(p), ...p.metrics[metric] }));
  const chart = Plot.plot({
    ...baseOptions(width),
    height: 26 * rows.length + 60,
    marginLeft: 430,
    marginRight: 60,
    x: { label: `Questions answered in the top ${k} (line = 95% range)`, labelAnchor: "center", labelArrow: "none", domain: [0, 1], grid: true, tickFormat: ".0%" },
    y: { label: null, domain: rows.map((r) => r.label) },
    marks: [
      Plot.ruleY(rows, { y: "label", x1: "low", x2: "high", stroke: css("--accent"), strokeWidth: 2 }),
      Plot.tickX(rows, { y: "label", x: "low", stroke: css("--accent") }),
      Plot.tickX(rows, { y: "label", x: "high", stroke: css("--accent") }),
      Plot.dot(rows, { y: "label", x: "mean", fill: css("--accent"), r: 4 }),
      Plot.text(rows, { y: "label", x: 1, text: (d: Estimate) => `${(d.mean * 100).toFixed(1)}%`, textAnchor: "start", dx: 10, fontFamily: css("--font-mono") }),
    ],
  });
  return accessible(chart, `${metric}@${k} with 95% intervals for each of ${rows.length} pipelines.`);
}

export function difference(d: Estimate, label: string, width: number, asPercent = false): Element {
  const span = Math.max(0.1, Math.abs(d.low), Math.abs(d.high)) * 1.2;
  const chart = Plot.plot({
    ...baseOptions(width),
    height: 130,
    marginLeft: 24,
    marginRight: 24,
    marginBottom: 48,
    x: {
      label: `${label}: B minus A${asPercent ? ", in percentage points" : ""} (line = 95% range)`,
      labelAnchor: "center",
      labelArrow: "none",
      labelOffset: 40,
      domain: [-span, span],
      grid: true,
      tickFormat: asPercent ? (v: number) => `${v >= 0 ? "+" : ""}${(v * 100).toFixed(0)}` : "+.2f",
    },
    y: { axis: null },
    marks: [
      Plot.ruleX([0], { stroke: css("--text-muted"), strokeDasharray: "4 3" }),
      Plot.ruleY([0], { x1: d.low, x2: d.high, stroke: css("--accent"), strokeWidth: 3 }),
      Plot.dot([d], { x: "mean", y: 0, fill: css("--accent"), r: 6 }),
      Plot.text([d], { x: "mean", y: 0, text: (e: Estimate) => (e.mean >= 0 ? "+" : "") + (asPercent ? `${(e.mean * 100).toFixed(1)} pts` : e.mean.toFixed(3)), dy: -18, fontFamily: css("--font-mono") }),
    ],
  });
  return accessible(chart, `Difference in ${label}, B minus A: ${d.mean.toFixed(3)}, 95% interval ${d.low.toFixed(3)} to ${d.high.toFixed(3)}.`);
}
