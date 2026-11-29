"""Small SVG charts for the static report.

Rules from the design system: rate axes always span 0 to 1 (U1), every interval
is drawn, every series has its own marker shape and a direct label so nothing
depends on colour alone (U3), and only light horizontal gridlines are used.
"""

from __future__ import annotations

from html import escape
from typing import Any

SERIES = [f"var(--series-{i})" for i in range(1, 9)]
MARKERS = ("circle", "square", "diamond", "triangle", "triangle-down", "cross", "plus", "star")


def marker(shape: str, x: float, y: float, colour: str, size: float = 4.5) -> str:
    s = size
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{s}" fill="{colour}"/>'
    if shape == "square":
        return f'<rect x="{x - s:.1f}" y="{y - s:.1f}" width="{2 * s}" height="{2 * s}" fill="{colour}"/>'
    if shape == "diamond":
        pts = f"{x},{y - s - 1} {x + s + 1},{y} {x},{y + s + 1} {x - s - 1},{y}"
    elif shape == "triangle":
        pts = f"{x},{y - s - 1} {x + s + 1},{y + s} {x - s - 1},{y + s}"
    elif shape == "triangle-down":
        pts = f"{x},{y + s + 1} {x + s + 1},{y - s} {x - s - 1},{y - s}"
    else:
        width = 2.2 if shape in ("cross", "plus") else 1.6
        if shape == "cross":
            d = f"M{x - s},{y - s}L{x + s},{y + s}M{x - s},{y + s}L{x + s},{y - s}"
        elif shape == "plus":
            d = f"M{x - s},{y}L{x + s},{y}M{x},{y - s}L{x},{y + s}"
        else:
            d = f"M{x - s},{y}L{x + s},{y}M{x},{y - s}L{x},{y + s}M{x - s},{y - s}L{x + s},{y + s}"
        return f'<path d="{d}" stroke="{colour}" stroke-width="{width}" fill="none"/>'
    return f'<polygon points="{pts}" fill="{colour}"/>'


def dot_whisker(rows: list[dict[str, Any]], metric_label: str, width: int = 1100) -> str:
    """One row per pipeline: point estimate with its 95% interval, axis 0 to 1."""
    label_w, right, row_h, top = 430, 70, 26, 34
    plot_w = width - label_w - right
    height = top + row_h * len(rows) + 30

    def x(v: float) -> float:
        return label_w + max(0.0, min(1.0, v)) * plot_w

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="{escape(metric_label)} with 95% confidence intervals for each pipeline" '
        'class="chart" font-family="var(--font-sans)" font-size="12">'
    ]
    for tick in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        parts.append(
            f'<line x1="{x(tick):.1f}" x2="{x(tick):.1f}" y1="{top - 8}" y2="{height - 24}" '
            'stroke="var(--gridline)"/>'
            f'<text x="{x(tick):.1f}" y="{height - 8}" text-anchor="middle" '
            f'fill="var(--text-muted)" font-family="var(--font-mono)">{tick:.1f}</text>'
        )
    parts.append(
        f'<text x="{label_w}" y="14" fill="var(--text-muted)">{escape(metric_label)} '
        "(rate, 0 to 1; bars are 95% bootstrap intervals)</text>"
    )
    for i, row in enumerate(rows):
        y = top + i * row_h + row_h / 2
        e = row["estimate"]
        parts.append(
            f'<text x="{label_w - 10}" y="{y + 4:.1f}" text-anchor="end" fill="var(--text)">'
            f"{escape(row['label'])}</text>"
            f'<line x1="{x(e["low"]):.1f}" x2="{x(e["high"]):.1f}" y1="{y:.1f}" y2="{y:.1f}" '
            'stroke="var(--accent)" stroke-width="2"/>'
            f'<line x1="{x(e["low"]):.1f}" x2="{x(e["low"]):.1f}" y1="{y - 5:.1f}" y2="{y + 5:.1f}" stroke="var(--accent)"/>'
            f'<line x1="{x(e["high"]):.1f}" x2="{x(e["high"]):.1f}" y1="{y - 5:.1f}" y2="{y + 5:.1f}" stroke="var(--accent)"/>'
            + marker("circle", x(e["mean"]), y, "var(--accent)")
            + f'<text x="{width - right + 8}" y="{y + 4:.1f}" fill="var(--text)" '
            f'font-family="var(--font-mono)">{e["mean"]:.3f}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def rate_by_k(
    series: list[dict[str, Any]], ks: list[int], metric_label: str, width: int = 1100
) -> str:
    """Hit@k against k for up to eight pipelines, with intervals and end labels."""
    left, right, top, bottom = 48, 430, 20, 44
    height = 320
    plot_w, plot_h = width - left - right, height - top - bottom

    def x(i: int) -> float:
        return left + (plot_w * i / (len(ks) - 1) if len(ks) > 1 else plot_w / 2)

    def y(v: float) -> float:
        return top + plot_h * (1 - max(0.0, min(1.0, v)))

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="{escape(metric_label)} as k grows, for the top pipelines" class="chart" '
        'font-family="var(--font-sans)" font-size="12">'
    ]
    for tick in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        parts.append(
            f'<line x1="{left}" x2="{left + plot_w}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" '
            'stroke="var(--gridline)"/>'
            f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" text-anchor="end" '
            f'fill="var(--text-muted)" font-family="var(--font-mono)">{tick:.1f}</text>'
        )
    for i, k in enumerate(ks):
        parts.append(
            f'<text x="{x(i):.1f}" y="{height - 24}" text-anchor="middle" '
            f'fill="var(--text-muted)" font-family="var(--font-mono)">{k}</text>'
        )
    parts.append(
        f'<text x="{left + plot_w / 2:.1f}" y="{height - 4}" text-anchor="middle" '
        'fill="var(--text-muted)">k (number of retrieved chunks)</text>'
        f'<text x="12" y="{top + plot_h / 2:.1f}" transform="rotate(-90 12 {top + plot_h / 2:.1f})" '
        f'text-anchor="middle" fill="var(--text-muted)">{escape(metric_label)} (rate)</text>'
    )
    label_ys: list[float] = []
    for n, s in enumerate(series[:8]):
        colour, shape = SERIES[n], MARKERS[n]
        points = [(x(i), y(p["mean"]), p) for i, p in enumerate(s["points"])]
        path = "".join(
            f"{'M' if j == 0 else 'L'}{px:.1f},{py:.1f}" for j, (px, py, _) in enumerate(points)
        )
        parts.append(f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="1.5"/>')
        for px, _, p in points:
            parts.append(
                f'<line x1="{px:.1f}" x2="{px:.1f}" y1="{y(p["low"]):.1f}" y2="{y(p["high"]):.1f}" '
                f'stroke="{colour}" stroke-width="1"/>'
            )
        for px, py, _ in points:
            parts.append(marker(shape, px, py, colour))
        # Direct label at the line's end, nudged apart so labels never overlap.
        ly = points[-1][1] + 4
        for other in label_ys:
            if abs(ly - other) < 14:
                ly = other + 14
        label_ys.append(ly)
        parts.append(
            marker(shape, left + plot_w + 14, ly - 4, colour, 4)
            + f'<text x="{left + plot_w + 24}" y="{ly:.1f}" fill="var(--text)">'
            f"{escape(s['label'])}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)
