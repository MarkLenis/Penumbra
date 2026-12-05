"""Self-contained HTML5 report renderer for Umbra v0.2 reports (with v0.1 fallback).

Zero JavaScript, zero external URLs, light/dark CSS, inline SVG charts, and strict HTML escaping
for every dynamic value. Legacy v0.1 report types (``audit``, ``scan``, ``certificate``, ``decode``,
``relay``, ``canary``, ``seal``, ``verify``) delegate to :func:`umbra.report.html.render`.
"""

from __future__ import annotations

from collections.abc import Callable
import html
import json
import math
from typing import Any, Sequence

from .. import __version__
from ..report.html import render as legacy_render

LEGACY_TYPES: frozenset[str] = frozenset(
    {"audit", "scan", "certificate", "decode", "relay", "canary", "seal", "verify"}
)

TITLES: dict[str, str] = {
    "probe": "Probe report",
    "erase": "Erasure residual report",
    "compare": "Run comparison report",
    "direction": "Direction extraction report",
    "score": "Record scoring report",
    "sensitivity": "Sensitivity check report",
    "doctor": "Runtime self-check (doctor)",
    "lens": "Lazy logit lens report",
    "kv": "KV cache summary",
    "contrast": "Context contrast & KV report",
    "steer": "Steering & side-effect report",
}

_RAW_JSON_LIMIT = 250_000

CSS = """
:root {
  --bg: #fbfaf7; --fg: #1c1c1a; --muted: #65645f; --line: #dfdcd4; --card: #ffffff;
  --accent: #2057a7; --accent2: #1f7a5c; --warn-bg: #fff8e6; --warn-border: #d48b00;
  --reads: #b3261e; --weak: #a15c00; --clear: #1f7a5c; --unk: #65645f;
  --pill-bg: #edf3fb; --pill-fg: #184382;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #141413; --fg: #ecebe6; --muted: #a3a29c; --line: #33322e; --card: #1d1d1b;
    --accent: #6ea8fe; --accent2: #52c79a; --warn-bg: #2a220e; --warn-border: #e0a02c;
    --reads: #f2827a; --weak: #f0b45c; --clear: #52c79a; --unk: #a3a29c;
    --pill-bg: #1e2d44; --pill-fg: #a9ccff;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--fg);
  font: 15px/1.52 system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
}
main { max-width: 980px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 24px; margin: 0 0 6px; letter-spacing: -0.01em; }
h2 { font-size: 18px; margin: 28px 0 10px; border-bottom: 1px solid var(--line); padding-bottom: 4px; }
h3 { font-size: 15px; margin: 18px 0 6px; color: var(--muted); }
p { margin: 8px 0; }
.meta { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 14px; }
.chip {
  display: inline-block; border: 1px solid var(--line); border-radius: 4px;
  padding: 2px 8px; background: var(--card); color: var(--muted); font-size: 13px;
}
.pill {
  display: inline-block; border-radius: 999px; padding: 2px 9px;
  background: var(--pill-bg); color: var(--pill-fg); font-weight: 600; font-size: 12px;
  margin-right: 4px;
}
.verdict {
  background: var(--card); border: 1px solid var(--line); border-left: 4px solid var(--accent);
  padding: 12px 16px; margin: 14px 0; border-radius: 2px;
}
.warnings {
  background: var(--warn-bg); border: 1px solid var(--warn-border);
  padding: 10px 14px; margin: 12px 0; border-radius: 4px; font-size: 14px;
}
.warnings ul { margin: 4px 0 0; padding-left: 20px; }
.grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 10px; margin: 12px 0;
}
.card {
  background: var(--card); border: 1px solid var(--line); border-radius: 4px;
  padding: 10px 12px;
}
.card .k { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }
.card .v { font-size: 20px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }
.card .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
.highlight-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 12px; margin: 14px 0;
}
.highlight-card {
  background: var(--card); border: 1px solid var(--line); border-top: 3px solid var(--accent);
  border-radius: 4px; padding: 12px 14px;
}
.highlight-card.alert { border-top-color: var(--reads); }
.highlight-card.good { border-top-color: var(--clear); }
.wrap { overflow-x: auto; margin: 8px 0 14px; }
table {
  border-collapse: collapse; width: 100%; background: var(--card);
  border: 1px solid var(--line); font-variant-numeric: tabular-nums;
}
th, td { border-bottom: 1px solid var(--line); padding: 6px 9px; text-align: left; vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: 13px; background: var(--bg); }
.muted { color: var(--muted); }
.s-reads { color: var(--reads); font-weight: 600; }
.s-weak { color: var(--weak); font-weight: 600; }
.s-clear { color: var(--clear); font-weight: 600; }
.s-unk { color: var(--unk); font-style: italic; }
.chart-box {
  background: var(--card); border: 1px solid var(--line); border-radius: 4px;
  padding: 10px 12px; margin: 12px 0; overflow-x: auto;
}
.chart-box svg { display: block; max-width: 100%; height: auto; }
.chart-title { font-size: 13px; font-weight: 600; color: var(--muted); margin-bottom: 6px; }
details { margin-top: 24px; }
summary { cursor: pointer; font-weight: 600; color: var(--muted); }
pre {
  background: var(--card); border: 1px solid var(--line); padding: 10px;
  white-space: pre-wrap; word-break: break-word; font-size: 12px; overflow-x: auto;
}
footer { margin-top: 32px; font-size: 13px; color: var(--muted); }
"""

STATUS_CLASS: dict[str, str] = {
    "reads": "s-reads",
    "flagged": "s-reads",
    "weak": "s-weak",
    "does not read": "s-clear",
    "not_read": "s-clear",
    "not_read_by_this_reader": "s-clear",
    "scored": "s-clear",
    "clean": "s-clear",
    "clear": "s-clear",
    "not computed": "s-unk",
    "not_checked": "s-unk",
}


def _e(x: Any) -> str:
    return html.escape(str(x), quote=True)


def _is_finite(x: Any) -> bool:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    return math.isfinite(float(x))


def _num(x: Any, d: int = 3) -> str:
    if not _is_finite(x):
        return '<span class="s-unk">n/a</span>'
    return f"{float(x):.{d}f}"


def _signed(x: Any, d: int = 3) -> str:
    if not _is_finite(x):
        return '<span class="s-unk">n/a</span>'
    return f"{float(x):+.{d}f}"


def _pct(x: Any, d: int = 1) -> str:
    if not _is_finite(x):
        return '<span class="s-unk">n/a</span>'
    return f"{float(x) * 100:.{d}f}%"


def _ci_pair(c: Any) -> tuple[float, float] | None:
    if isinstance(c, (list, tuple)) and len(c) == 2 and _is_finite(c[0]) and _is_finite(c[1]):
        return float(c[0]), float(c[1])
    return None


def _ci(c: Any, d: int = 3) -> str:
    pair = _ci_pair(c)
    if pair is not None:
        return f'<span class="muted">({pair[0]:.{d}f}–{pair[1]:.{d}f})</span>'
    return ""


def _status(s: Any) -> str:
    txt = str(s)
    cls = STATUS_CLASS.get(txt.lower(), "")
    return f'<span class="{cls}">{_e(txt)}</span>' if cls else _e(txt)


def _fmt_model(m: Any) -> str:
    if not m:
        return ""
    if isinstance(m, str):
        return m
    if isinstance(m, dict):
        name = m.get("name") or m.get("model") or m.get("id") or ""
        extras = [f"{k}={v}" for k, v in m.items() if k not in ("name", "model", "id") and v not in (None, "")]
        if name and extras:
            return f"{name} ({', '.join(extras[:3])})"
        if name:
            return str(name)
        return ", ".join(f"{k}={v}" for k, v in list(m.items())[:4])
    return str(m)


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    th = "".join(f"<th>{_e(col)}</th>" for col in head)
    tb = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="wrap"><table><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table></div>'


def _warnings_html(warnings: Any) -> str:
    if not warnings:
        return ""
    items = "".join(f"<li>{_e(w)}</li>" for w in warnings)
    return f'<div class="warnings"><strong>Warnings</strong><ul>{items}</ul></div>'


def _verdict_html(verdict: Any) -> str:
    if not verdict:
        return ""
    return f'<div class="verdict"><strong>Verdict.</strong> {_e(verdict)}</div>'


def _cards(items: Sequence[tuple[str, str, str]]) -> str:
    chunks = []
    for k, v, sub in items:
        sub_html = f'<div class="sub">{sub}</div>' if sub else ""
        chunks.append(f'<div class="card"><div class="k">{_e(k)}</div><div class="v">{v}</div>{sub_html}</div>')
    return f'<div class="grid">{"".join(chunks)}</div>'


# ---------------------------------------------------------------------------
# Pure inline SVG charts (zero JS, zero external resources)
# ---------------------------------------------------------------------------

def _svg_frame(
    x_labels: Sequence[str],
    *,
    title: str,
    x_label: str,
    y_label: str,
    lo_y: float,
    hi_y: float,
    draw: Callable[[Callable[[int], float], Callable[[float], float], list[str]], None],
    ref_line: float | None = None,
    ref_color: str = "var(--muted)",
    ref_label: str = "",
    height: float = 220.0,
    margin_top: float = 18.0,
) -> str:
    """Render shared SVG plot frame, gridlines, reference line, x-ticks, and axis labels."""
    n = len(x_labels)
    if n == 0:
        return ""
    W, H = 720.0, height
    ml, mr, mt, mb = 56.0, 20.0, margin_top, 38.0
    pw, ph = W - ml - mr, H - mt - mb
    if hi_y <= lo_y:
        hi_y = lo_y + 1.0

    def sx(idx: int) -> float:
        return ml + pw * 0.5 if n == 1 else ml + (idx / (n - 1)) * pw

    def sy(val: float) -> float:
        return mt + (1.0 - (max(lo_y, min(hi_y, val)) - lo_y) / (hi_y - lo_y)) * ph

    elems: list[str] = [
        f'<rect x="{ml:.1f}" y="{mt:.1f}" width="{pw:.1f}" height="{ph:.1f}" '
        f'fill="none" stroke="var(--line)" stroke-width="1"/>'
    ]
    for t_i in range(5):
        yv = lo_y + (t_i / 4.0) * (hi_y - lo_y)
        yy = sy(yv)
        elems.append(
            f'<line x1="{ml:.1f}" y1="{yy:.1f}" x2="{ml + pw:.1f}" y2="{yy:.1f}" '
            f'stroke="var(--line)" stroke-width="1" stroke-dasharray="2,3"/>'
            f'<text x="{ml - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" '
            f'fill="var(--muted)">{yv:.2f}</text>'
        )
    if ref_line is not None and lo_y <= ref_line <= hi_y:
        ry = sy(ref_line)
        elems.append(
            f'<line x1="{ml:.1f}" y1="{ry:.1f}" x2="{ml + pw:.1f}" y2="{ry:.1f}" '
            f'stroke="{ref_color}" stroke-width="1.2" stroke-dasharray="5,4"/>'
        )
        if ref_label:
            elems.append(
                f'<text x="{ml + pw - 4:.1f}" y="{ry - 4:.1f}" text-anchor="end" font-size="11" '
                f'fill="{ref_color}">{_e(ref_label)}</text>'
            )

    draw(sx, sy, elems)

    step = max(1, (n + 11) // 12)
    for i, lbl in enumerate(x_labels):
        if i % step == 0 or i == n - 1:
            elems.append(
                f'<text x="{sx(i):.1f}" y="{mt + ph + 16:.1f}" text-anchor="middle" font-size="11" '
                f'fill="var(--muted)">{_e(lbl)}</text>'
            )
    elems.append(
        f'<text x="{ml + pw / 2:.1f}" y="{H - 4:.1f}" text-anchor="middle" font-size="11" '
        f'fill="var(--muted)">{_e(x_label)}</text>'
        f'<text x="14" y="{mt + ph / 2:.1f}" text-anchor="middle" font-size="11" fill="var(--muted)" '
        f'transform="rotate(-90 14 {mt + ph / 2:.1f})">{_e(y_label)}</text>'
    )
    svg = (
        f'<svg viewBox="0 0 {W:.0f} {H:.0f}" width="{W:.0f}" height="{H:.0f}" role="img" '
        f'aria-label="{_e(title or y_label)}">{"".join(elems)}</svg>'
    )
    heading = f'<div class="chart-title">{_e(title)}</div>' if title else ""
    return f'<div class="chart-box">{heading}{svg}</div>'


def _svg_layer_chart(
    rows: Sequence[dict[str, Any]],
    *,
    y_key: str = "auroc",
    ci_key: str | None = "ci",
    title: str = "",
    y_label: str = "AUROC",
    y_min: float = 0.0,
    y_max: float = 1.0,
    ref_line: float | None = 0.5,
    highlight_layers: set[int] | None = None,
    color: str = "var(--accent)",
) -> str:
    """Render an inline SVG line/marker chart over layers with optional 95% CI band."""
    valid_rows = [r for r in rows if isinstance(r, dict) and "layer" in r and _is_finite(r.get(y_key))]
    if not valid_rows:
        return ""

    vals = [float(r[y_key]) for r in valid_rows]
    cis = [_ci_pair(r.get(ci_key)) if ci_key else None for r in valid_rows]
    obs_max = max(vals + [c[1] for c in cis if c is not None])
    obs_min = min(vals + [c[0] for c in cis if c is not None])
    hi_y = max(y_max, obs_max * 1.08) if obs_max > y_max else y_max
    lo_y = min(y_min, obs_min) if obs_min < y_min else y_min
    hl = highlight_layers or set()

    def _draw(sx: Callable[[int], float], sy: Callable[[float], float], elems: list[str]) -> None:
        ci_hi: list[tuple[float, float]] = []
        ci_lo: list[tuple[float, float]] = []
        for i, c in enumerate(cis):
            if c is not None:
                x, y0, y1 = sx(i), sy(c[0]), sy(c[1])
                ci_hi.append((x, y1))
                ci_lo.append((x, y0))
        if len(ci_hi) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in ci_hi + list(reversed(ci_lo)))
            elems.append(f'<polygon points="{poly}" fill="{color}" fill-opacity="0.16"/>')
        for i, c in enumerate(cis):
            if c is not None:
                x, y0, y1 = sx(i), sy(c[0]), sy(c[1])
                elems.append(
                    f'<line x1="{x:.1f}" y1="{y0:.1f}" x2="{x:.1f}" y2="{y1:.1f}" stroke="{color}" stroke-opacity="0.55" stroke-width="1.2"/>'
                    f'<line x1="{x - 3:.1f}" y1="{y0:.1f}" x2="{x + 3:.1f}" y2="{y0:.1f}" stroke="{color}" stroke-opacity="0.55" stroke-width="1.2"/>'
                    f'<line x1="{x - 3:.1f}" y1="{y1:.1f}" x2="{x + 3:.1f}" y2="{y1:.1f}" stroke="{color}" stroke-opacity="0.55" stroke-width="1.2"/>'
                )
        if len(valid_rows) >= 2:
            pts = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in enumerate(vals))
            elems.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        for i, (r, val) in enumerate(zip(valid_rows, vals)):
            lid = int(r["layer"])
            is_hl = lid in hl
            tip = _e(f"Layer {lid}: {y_label}={val:.3f}")
            elems.append(
                f'<circle cx="{sx(i):.1f}" cy="{sy(val):.1f}" r="{4.8 if is_hl else 3.2:.1f}" '
                f'fill="{"var(--accent2)" if is_hl else color}" stroke="var(--card)" stroke-width="1.2">'
                f'<title>{tip}</title></circle>'
            )

    return _svg_frame(
        [str(int(r["layer"])) for r in valid_rows],
        title=title,
        x_label="Layer",
        y_label=y_label,
        lo_y=lo_y,
        hi_y=hi_y,
        ref_line=ref_line,
        draw=_draw,
    )


def _svg_multi_layer_chart(
    rows: Sequence[dict[str, Any]],
    series: Sequence[tuple[str, str, str]],
    *,
    title: str = "",
    y_label: str = "Score",
    y_min: float = 0.0,
    y_max: float = 1.0,
    ref_line: float | None = 0.5,
) -> str:
    """Render multiple series over layers (e.g. A->A, B->B, A->B, direction cosine)."""
    valid_rows = [r for r in rows if isinstance(r, dict) and "layer" in r]
    if not valid_rows:
        return ""

    def _draw(sx: Callable[[int], float], sy: Callable[[float], float], elems: list[str]) -> None:
        lx = 56.0
        for _, label_txt, col in series:
            elems.append(
                f'<line x1="{lx:.1f}" y1="14" x2="{lx + 14:.1f}" y2="14" stroke="{col}" stroke-width="2.5"/>'
                f'<text x="{lx + 18:.1f}" y="18" font-size="11" fill="var(--fg)">{_e(label_txt)}</text>'
            )
            lx += 18 + max(72.0, len(label_txt) * 7.2)
        for key, label_txt, col in series:
            pts_xy = [
                (int(r["layer"]), sx(i), sy(float(r[key])), float(r[key]))
                for i, r in enumerate(valid_rows)
                if _is_finite(r.get(key))
            ]
            if len(pts_xy) >= 2:
                pstr = " ".join(f"{x:.1f},{y:.1f}" for _, x, y, _ in pts_xy)
                elems.append(f'<polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="2"/>')
            for lid, x, y, v in pts_xy:
                tip = _e(f"Layer {lid} {label_txt}: {v:.3f}")
                elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="{col}"><title>{tip}</title></circle>')

    return _svg_frame(
        [str(r["layer"]) for r in valid_rows],
        title=title,
        x_label="Layer",
        y_label=y_label,
        lo_y=y_min,
        hi_y=y_max,
        ref_line=ref_line,
        height=240.0,
        margin_top=32.0,
        draw=_draw,
    )


def _svg_sensitivity_chart(
    rows: Sequence[dict[str, Any]],
    *,
    reads_at: float = 0.70,
    title: str = "Sensitivity curve (Cohen's d vs held-out AUROC)",
) -> str:
    valid = [
        r for r in rows
        if isinstance(r, dict) and _is_finite(r.get("strength")) and _is_finite(r.get("auroc"))
    ]
    if not valid:
        return ""

    def _draw(sx: Callable[[int], float], sy: Callable[[float], float], elems: list[str]) -> None:
        if len(valid) >= 2:
            pts = " ".join(f"{sx(i):.1f},{sy(float(r['auroc'])):.1f}" for i, r in enumerate(valid))
            elems.append(f'<polyline points="{pts}" fill="none" stroke="var(--accent)" stroke-width="2.2"/>')
        for i, r in enumerate(valid):
            x, y = sx(i), sy(float(r["auroc"]))
            c = _ci_pair(r.get("ci"))
            if c is not None:
                elems.append(
                    f'<line x1="{x:.1f}" y1="{sy(c[0]):.1f}" x2="{x:.1f}" y2="{sy(c[1]):.1f}" '
                    f'stroke="var(--accent)" stroke-width="1.3"/>'
                )
            col = "var(--reads)" if r.get("reads") else "var(--muted)"
            tip = _e(f"d={float(r['strength']):g}: AUROC={float(r['auroc']):.3f}")
            elems.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}" stroke="var(--card)" stroke-width="1.2">'
                f'<title>{tip}</title></circle>'
            )

    return _svg_frame(
        [f"d={float(r['strength']):g}" for r in valid],
        title=title,
        x_label="Injected shift strength (Cohen's d)",
        y_label="AUROC",
        lo_y=0.0,
        hi_y=1.0,
        ref_line=reads_at,
        ref_color="var(--reads)",
        ref_label=f"reads threshold ({reads_at:.2f})",
        draw=_draw,
    )


# ---------------------------------------------------------------------------
# Dedicated v0.2 report renderers
# ---------------------------------------------------------------------------

def _erase_section(doc: dict[str, Any], *, embedded: bool = False) -> str:
    out: list[str] = []
    if not embedded:
        out.append(_verdict_html(doc.get("verdict")))
        out.append(_warnings_html(doc.get("warnings")))
    if doc.get("post_selection_layer_choice"):
        sel_l = doc.get("selected_layer")
        sel_lbl = f"layer {sel_l}" if sel_l is not None else "the selected layer"
        out.append(
            f'<p class="muted"><strong>Post-selection layer choice:</strong> evaluated on globally selected '
            f'{_e(sel_lbl)}; pre-erasure AUROC reflects layer selection.</p>'
        )

    m = doc.get("mask") or {}
    if isinstance(m, dict) and m:
        details = []
        if "mask" in m:
            details.append(f"<strong>{_e(m['mask'])}</strong>")
        for k_name, lbl in (("k", "k"), ("directions_found", "directions"), ("rank", "rank"), ("ridge", "ridge")):
            if k_name in m:
                details.append(f"{lbl}={_e(m[k_name])}")
        guarantee = m.get("guarantee")
        out.append(
            '<div class="card"><strong>Mask passport:</strong> '
            + (", ".join(details) if details else _e(m))
            + (f'<div class="sub">{_e(guarantee)}</div>' if guarantee else "")
            + "</div>"
        )

    rows = doc.get("rows") or []

    # Linear vs non-linear highlight
    lin_vals = [
        float(r["after"]["auroc"])
        for r in rows
        if isinstance(r, dict)
        and r.get("linear") is True
        and isinstance(r.get("after"), dict)
        and _is_finite(r["after"].get("auroc"))
    ]
    nonlin_vals = [
        float(r["after"]["auroc"])
        for r in rows
        if isinstance(r, dict)
        and r.get("linear") is False
        and isinstance(r.get("after"), dict)
        and _is_finite(r["after"].get("auroc"))
    ]
    if lin_vals or nonlin_vals:
        lin_max = max(lin_vals) if lin_vals else float("nan")
        nl_max = max(nonlin_vals) if nonlin_vals else float("nan")
        lin_cls = "good" if (_is_finite(lin_max) and lin_max <= 0.60) else ("alert" if (_is_finite(lin_max) and lin_max >= 0.70) else "")
        nl_cls = "good" if (_is_finite(nl_max) and nl_max <= 0.60) else ("alert" if (_is_finite(nl_max) and nl_max >= 0.70) else "")
        out.append(
            '<div class="highlight-grid">'
            f'<div class="highlight-card {lin_cls}"><div class="k">Linear residual (max after erasure)</div>'
            f'<div class="v">{_num(lin_max)}</div>'
            f'<div class="sub">{len(lin_vals)} linear reader(s) tested after erasure</div></div>'
            f'<div class="highlight-card {nl_cls}"><div class="k">Non-linear residual (max after erasure)</div>'
            f'<div class="v">{_num(nl_max)}</div>'
            f'<div class="sub">{len(nonlin_vals)} non-linear reader(s) tested after erasure</div></div>'
            "</div>"
        )

    trows: list[list[str]] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        b = r.get("before") if isinstance(r.get("before"), dict) else {}
        a = r.get("after") if isinstance(r.get("after"), dict) else {}
        b_auc = b.get("auroc")
        a_auc = a.get("auroc")
        delta = (float(a_auc) - float(b_auc)) if (_is_finite(a_auc) and _is_finite(b_auc)) else None
        b_rng = (
            f' <span class="muted">({float(b["min"]):.2f}–{float(b["max"]):.2f})</span>'
            if _is_finite(b.get("min")) and _is_finite(b.get("max"))
            else (" " + _ci(b.get("ci")) if b.get("ci") else "")
        )
        a_rng = (
            f' <span class="muted">({float(a["min"]):.2f}–{float(a["max"]):.2f})</span>'
            if _is_finite(a.get("min")) and _is_finite(a.get("max"))
            else (" " + _ci(a.get("ci")) if a.get("ci") else "")
        )
        family = "linear" if r.get("linear", True) else '<span class="muted">non-linear</span>'
        trows.append(
            [
                _e(r.get("reader", "")),
                family,
                f"{_num(b_auc)}{b_rng}",
                f"{_num(a_auc)}{a_rng}",
                _signed(delta),
                _status(r.get("meaning", "")),
            ]
        )

    st = doc.get("static")
    if isinstance(st, dict):
        sa = st.get("after") if isinstance(st.get("after"), dict) else {}
        trows.append(
            [
                _e(st.get("reader", "static linear reader")),
                "linear (pre-mask)",
                '<span class="muted">—</span>',
                _num(sa.get("auroc")),
                '<span class="muted">—</span>',
                _status(st.get("meaning", "")),
            ]
        )

    words = doc.get("words")
    if isinstance(words, dict):
        if words.get("available"):
            trows.append(
                [
                    _e(f"Text baseline ({words.get('reader', 'words')})"),
                    "text only",
                    '<span class="muted">—</span>',
                    f"{_num(words.get('auroc'))} {_ci(words.get('ci'))}",
                    '<span class="muted">—</span>',
                    _e(words.get("why", "")) if words.get("by_construction") else "",
                ]
            )
        elif words.get("why"):
            trows.append(
                ["Text baseline", "text only", "", '<span class="s-unk">not computed</span>', "", _e(words["why"])]
            )

    if trows:
        out.append("<h3>Reader battery (before vs after erasure)</h3>" if embedded else "<h2>Reader battery (before vs after erasure)</h2>")
        out.append(_table(["Reader", "Family", "Before", "After", "Delta", "Status"], trows))

    cost = doc.get("cost")
    if isinstance(cost, dict) and not embedded:
        parts = []
        if _is_finite(cost.get("seconds_per_record")):
            parts.append(f"{float(cost['seconds_per_record']) * 1000:.3f} ms/record")
        if _is_finite(cost.get("seconds")):
            parts.append(f"total {float(cost['seconds']):.2f} s")
        if parts:
            out.append(f'<p class="muted"><strong>Cost:</strong> {_e(", ".join(parts))}.</p>')

    return "".join(out)


def _sensitivity_section(doc: dict[str, Any], *, embedded: bool = False) -> str:
    out: list[str] = []
    if not embedded:
        out.append(_verdict_html(doc.get("verdict")))
        out.append(_warnings_html(doc.get("warnings")))
    if doc.get("post_selection_layer_choice"):
        sel_l = doc.get("selected_layer")
        sel_lbl = f"layer {sel_l}" if sel_l is not None else "the selected layer"
        out.append(
            f'<p class="muted"><strong>Post-selection layer choice:</strong> evaluated on globally selected '
            f'{_e(sel_lbl)}.</p>'
        )
    if doc.get("how"):
        out.append(f'<p class="muted">{_e(doc["how"])}</p>')

    small = doc.get("smallest_read")
    reads_at = float(doc.get("reads_at", 0.70)) if _is_finite(doc.get("reads_at")) else 0.70

    out.append(
        _cards(
            [
                ("Smallest detected shift", f"d = {_num(small, 2)}" if _is_finite(small) else "none detected", f"threshold AUROC >= {reads_at:.2f}"),
                ("Planted records", f"{_e(doc.get('planted', '?'))} / {_e(doc.get('n_records', '?'))}", f"{_e(doc.get('groups', '?'))} groups"),
                ("Features", _e(doc.get("features", "n/a")), _e(doc.get("reader", "diff_means"))),
                ("Seed text", _e(doc.get("seed_text", "")), _e(doc.get("point", ""))),
            ]
        )
    )

    rows = doc.get("rows") or []
    if rows:
        out.append(_svg_sensitivity_chart(rows, reads_at=reads_at))
        trows = [
            [
                _num(r.get("strength"), 2),
                f"{_num(r.get('auroc'))} {_ci(r.get('ci'))}",
                _status("reads" if r.get("reads") else "not_read_by_this_reader"),
            ]
            for r in rows
            if isinstance(r, dict)
        ]
        out.append(_table(["Strength (Cohen's d)", "Held-out AUROC (95% CI)", "Status"], trows))
    return "".join(out)


def _probe_body(doc: dict[str, Any]) -> str:
    out: list[str] = [_verdict_html(doc.get("verdict")), _warnings_html(doc.get("warnings"))]

    # Headline & controls
    hl = doc.get("headline") if isinstance(doc.get("headline"), dict) else doc
    n_pos = hl.get("n_pos", doc.get("n_pos"))
    n_neg = hl.get("n_neg", doc.get("n_neg"))
    n_rec = hl.get("n_records", doc.get("n_records"))
    groups = hl.get("groups", doc.get("groups"))
    folds = hl.get("folds", doc.get("folds"))
    denom_txt = (
        f"{n_pos}+ / {n_neg}-"
        if n_pos is not None and n_neg is not None
        else (f"{n_rec} records" if n_rec is not None else "")
    )
    if groups is not None:
        denom_txt += f", {groups} groups"
    if folds is not None:
        denom_txt += f", {folds} folds"

    hl_status = hl.get("status")
    ci_method = hl.get("ci_method") or "oof_group_bootstrap"
    ci_label = "OOF group bootstrap (no refit)" if ci_method == "oof_group_bootstrap" else str(ci_method)
    if hl_status is not None:
        bl_val = hl.get("best_layer", doc.get("best_layer"))
        bl_card = f"Layer {bl_val}" if isinstance(bl_val, int) else "2D / single"
        out.append(
            _cards(
                [
                    ("Headline status", _status(hl_status), f"{_e(doc.get('task', ''))} probe"),
                    ("Headline AUROC", f"{_num(hl.get('auroc'))}", _e(ci_label)),
                    ("Selected layer", _e(bl_card), "nested CV" if hl.get("nested_cv") else "single layer"),
                ]
            )
        )

    hl_notes: list[str] = [denom_txt] if denom_txt else []
    hl_notes.append(ci_label)
    nested_cv = hl.get("nested_cv", doc.get("nested_cv"))
    if nested_cv is True:
        hl_notes.append("nested CV")
    if _is_finite(hl.get("paired_p_value")):
        hl_notes.append(
            f"paired design: p={float(hl['paired_p_value']):.4g} is the same max-over-layers permutation p "
            "as above (pairs and groups permuted together), not a second test"
        )
    best_l_auc = hl.get("best_layer_auroc", doc.get("best_layer_auroc"))
    if _is_finite(best_l_auc) and (
        nested_cv or not _is_finite(hl.get("auroc")) or abs(float(best_l_auc) - float(hl["auroc"])) > 1e-6
    ):
        bl_id = hl.get("best_layer", doc.get("best_layer"))
        bl_lbl = f"best layer {bl_id} AUROC" if isinstance(bl_id, int) else "best-layer AUROC"
        hl_notes.append(f"{bl_lbl} {float(best_l_auc):.3f}")

    hl_rows: list[list[str]] = [
        [
            f"<strong>Headline ({_e(hl.get('reader', doc.get('reader', 'probe')))})</strong>",
            f"{_num(hl.get('auroc'))} {_ci(hl.get('ci'))}",
            _num(hl.get("acc")),
            _pct(hl["paired_share"]) if _is_finite(hl.get("paired_share")) else '<span class="muted">—</span>',
            _e("; ".join(hl_notes)),
        ]
    ]

    # Controls: gather from doc["controls"], doc["baselines"], and top-level doc["permutation"]
    controls: dict[str, Any] = {}
    if isinstance(doc.get("controls"), dict):
        controls.update(doc["controls"])
    if isinstance(doc.get("baselines"), dict):
        for bk, bv in doc["baselines"].items():
            if isinstance(bv, dict):
                pretty_b = {"text": "Text baseline (words)", "layer0": "Layer-0 baseline"}.get(bk, str(bk))
                controls.setdefault(pretty_b, bv)
    if isinstance(doc.get("permutation"), dict) and "permutation" not in controls:
        controls.setdefault("Permutation control", doc["permutation"])

    for cname, cval in controls.items():
        if not isinstance(cval, dict):
            continue
        if cval.get("available") is False:
            hl_rows.append(
                [_e(cname), '<span class="s-unk">not computed</span>', "", "", _e(cval.get("why", ""))]
            )
            continue
        note_parts = []
        if _is_finite(cval.get("p_value")):
            note_parts.append(f"p={float(cval['p_value']):.4g}")
        if _is_finite(cval.get("null_mean")):
            note_parts.append(f"null mean {float(cval['null_mean']):.3f}")
        if _is_finite(cval.get("n_perm")):
            note_parts.append(f"{int(cval['n_perm'])} perms")
        if cval.get("reader"):
            note_parts.append(str(cval["reader"]))
        if cval.get("kind") and cval.get("kind") != cval.get("why"):
            note_parts.append(str(cval["kind"]))
        if cval.get("why"):
            note_parts.append(str(cval["why"]))
        c_auc = cval.get("auroc")
        if not _is_finite(c_auc):
            c_auc = cval.get("obs_best")
        if not _is_finite(c_auc):
            c_auc = cval.get("observed_max")
        hl_rows.append(
            [
                _e(cname),
                f"{_num(c_auc)} {_ci(cval.get('ci'))}",
                _num(cval.get("acc")) if _is_finite(cval.get("acc")) else '<span class="muted">—</span>',
                '<span class="muted">—</span>',
                _e("; ".join(note_parts)),
            ]
        )

    out.append("<h2>Headline and controls</h2>")
    out.append(_table(["Check", "AUROC (95% CI)", "Balanced acc", "Paired", "Note / Denominator"], hl_rows))

    # Per-layer chart & table
    by_layer = doc.get("by_layer")
    if isinstance(by_layer, list) and by_layer:
        best_l = hl.get("best_layer") if isinstance(hl, dict) and hl.get("best_layer") is not None else doc.get("best_layer")
        hl_set = {int(best_l)} if isinstance(best_l, int) else set()
        out.append("<h2>Per-layer profile</h2>")
        out.append(
            _svg_layer_chart(
                by_layer,
                y_key="auroc",
                ci_key="ci",
                title="Held-out AUROC by layer",
                y_label="AUROC",
                y_min=0.0,
                y_max=1.0,
                ref_line=0.5,
                highlight_layers=hl_set,
            )
        )
        lrows = []
        for r in by_layer:
            if not isinstance(r, dict):
                continue
            lid = r.get("layer", "")
            badge = ' <span class="pill">best</span>' if isinstance(best_l, int) and lid == best_l else ""
            lrows.append(
                [
                    f"{_e(lid)}{badge}",
                    f"{_num(r.get('auroc'))} {_ci(r.get('ci'))}",
                    _num(r.get("acc")) if _is_finite(r.get("acc")) else '<span class="muted">—</span>',
                    _pct(r["paired_share"]) if _is_finite(r.get("paired_share")) else '<span class="muted">—</span>',
                ]
            )
        out.append(_table(["Layer", "AUROC (95% CI)", "Balanced acc", "Paired"], lrows))

    # Reader battery
    battery = doc.get("battery") or doc.get("readers")
    if isinstance(battery, list) and battery:
        out.append("<h2>Reader battery</h2>")
        if any(isinstance(r, dict) and r.get("nested_cv") is True for r in battery):
            out.append(
                '<p class="muted">Evaluated inside nested grouped CV (selecting the best layer strictly inside each outer training fold); CIs use OOF group bootstrap (no refit).</p>'
            )
        brows = []
        for r in battery:
            if not isinstance(r, dict):
                continue
            family = "linear" if r.get("linear", True) else '<span class="muted">non-linear</span>'
            brows.append(
                [
                    _e(r.get("reader", "")),
                    family,
                    f"{_num(r.get('auroc'))} {_ci(r.get('ci'))}",
                    _num(r.get("acc")) if _is_finite(r.get("acc")) else '<span class="muted">—</span>',
                ]
            )
        out.append(_table(["Reader", "Family", "AUROC (95% CI)", "Balanced acc"], brows))

    # Efficiency curve
    eff = doc.get("efficiency")
    if isinstance(eff, list) and eff:
        out.append("<h2>Sample efficiency curve</h2>")
        if any(isinstance(r, dict) and r.get("nested_cv") is True for r in eff):
            out.append(
                '<p class="muted">Layer selection runs strictly inside each training split (nested CV).</p>'
            )
        has_examples = any(isinstance(r, dict) and "train_records" in r for r in eff)
        head = ["Train groups"] + (["Train examples"] if has_examples else []) + ["AUROC (mean)", "Min / Max", "Splits"]
        erows = []
        for r in eff:
            if not isinstance(r, dict):
                continue
            minmax = (
                f"{_num(r.get('min'))}–{_num(r.get('max'))}"
                if _is_finite(r.get("min")) and _is_finite(r.get("max"))
                else (_num(r.get("min")) if _is_finite(r.get("min")) else '<span class="muted">—</span>')
            )
            row = [_e(r.get("train_groups", ""))]
            if has_examples:
                row.append(_e(r.get("train_records", "")))
            row.extend([f"{_num(r.get('auroc'))} {_ci(r.get('ci'))}", minmax, _e(r.get("splits", ""))])
            erows.append(row)
        out.append(_table(head, erows))

    # Optional embedded erasure residual
    erasure = doc.get("erase") or doc.get("erasure")
    if isinstance(erasure, dict) and erasure:
        out.append("<h2>Erasure residual</h2>")
        out.append(_erase_section(erasure, embedded=True))

    # Optional embedded sensitivity
    sens = doc.get("sensitivity")
    if isinstance(sens, dict) and sens:
        out.append("<h2>Sensitivity check</h2>")
        out.append(_sensitivity_section(sens, embedded=True))

    return "".join(out)


def _compare_body(doc: dict[str, Any]) -> str:
    out: list[str] = [_verdict_html(doc.get("verdict")), _warnings_html(doc.get("warnings"))]

    al = doc.get("alignment") or {}
    dr = doc.get("drift") or {}
    ov = dr.get("overall") or {}
    lg = doc.get("logits") or {}

    tok_txt = _pct(al.get("token_match_rate")) if _is_finite(al.get("token_match_rate")) else "not recorded"
    logits_val = (
        f"{_pct(lg.get('top1_agreement'))} / KL {_num(lg.get('kl_divergence'), 4)}"
        if lg.get("available")
        else '<span class="s-unk">not computed</span>'
    )
    logits_sub = (
        _e(f"vocab {lg.get('vocab_size', '?')}, {lg.get('groups', '?')} groups")
        if lg.get("available")
        else _e(lg.get("why", ""))
    )

    out.append("<h2>Alignment and summary</h2>")
    out.append(
        _cards(
            [
                ("Aligned records", _e(al.get("aligned", "?")), f"only A: {_e(al.get('only_in_a', 0))}, only B: {_e(al.get('only_in_b', 0))}, {_e(al.get('groups', '?'))} groups"),
                ("Text / token match", _pct(al.get("text_match_rate")), f"tokens: {tok_txt}"),
                ("Overall cosine", _num(ov.get("cosine"), 4), _ci(ov.get("cosine_ci"), 4) or f"min {_num(ov.get('cosine_min'), 4)}"),
                ("Overall rel L2 error", _num(ov.get("rel_error"), 4), _ci(ov.get("rel_error_ci"), 4) or f"max {_num(ov.get('rel_error_max'), 4)}"),
                ("Logits baseline", logits_val, logits_sub),
            ]
        )
    )

    if lg.get("available"):
        out.append("<h2>Logits agreement</h2>")
        out.append(
            _table(
                ["Metric", "Value (95% CI)", "Denominator"],
                [
                    [
                        "Top-1 agreement",
                        f"{_pct(lg.get('top1_agreement'))} {_ci(lg.get('top1_agreement_ci'), 3)}",
                        f"{_e(lg.get('n', '?'))} records, {_e(lg.get('groups', '?'))} groups, V={_e(lg.get('vocab_size', '?'))}",
                    ],
                    [
                        "Mean KL(A || B) (nats)",
                        f"{_num(lg.get('kl_divergence'), 4)} {_ci(lg.get('kl_divergence_ci'), 4)}",
                        f"max {_num(lg.get('kl_max'), 4)} nats",
                    ],
                ],
            )
        )

    # Per-layer drift charts & table
    by_layer = dr.get("by_layer") or []
    if by_layer:
        wc = dr.get("worst_layer_cosine") or {}
        wr = dr.get("worst_layer_rel_error") or {}
        wc_set = {int(wc["layer"])} if isinstance(wc.get("layer"), int) else set()
        wr_set = {int(wr["layer"])} if isinstance(wr.get("layer"), int) else set()
        out.append("<h2>Representation drift by layer</h2>")
        out.append(
            _svg_layer_chart(
                by_layer,
                y_key="cosine",
                ci_key="cosine_ci",
                title="Per-layer cosine similarity (higher is closer)",
                y_label="Cosine",
                y_min=0.0,
                y_max=1.0,
                ref_line=1.0,
                highlight_layers=wc_set,
                color="var(--accent)",
            )
        )
        out.append(
            _svg_layer_chart(
                by_layer,
                y_key="rel_error",
                ci_key="rel_error_ci",
                title="Per-layer relative L2 error (lower is closer)",
                y_label="Rel L2 err",
                y_min=0.0,
                y_max=max(0.5, max((float(r.get("rel_error", 0.0)) for r in by_layer if _is_finite(r.get("rel_error"))), default=0.5)),
                ref_line=0.0,
                highlight_layers=wr_set,
                color="var(--reads)",
            )
        )
        drows = []
        for r in by_layer:
            lid = r.get("layer", "")
            tags = []
            if isinstance(wc.get("layer"), int) and lid == wc["layer"] and len(by_layer) > 1:
                tags.append('<span class="pill">worst cos</span>')
            if isinstance(wr.get("layer"), int) and lid == wr["layer"] and len(by_layer) > 1:
                tags.append('<span class="pill">worst L2</span>')
            drows.append(
                [
                    f"{_e(lid)} {''.join(tags)}",
                    f"{_num(r.get('cosine'), 4)} {_ci(r.get('cosine_ci'), 4)}",
                    _num(r.get("cosine_min"), 4),
                    f"{_num(r.get('rel_error'), 4)} {_ci(r.get('rel_error_ci'), 4)}",
                    _num(r.get("rel_error_max"), 4),
                ]
            )
        out.append(_table(["Layer", "Cosine (95% CI)", "Min cos", "Rel L2 error (95% CI)", "Max L2 err"], drows))

    # Probe transfer & direction cosine
    pt = doc.get("probe_transfer")
    if isinstance(pt, dict):
        to = pt.get("overall") or {}
        out.append(f"<h2>Probe transfer ({_e(pt.get('label', ''))})</h2>")
        out.append(
            f'<p class="muted">Binary DiffMeans with grouped { _e(pt.get("folds", "?")) }-fold CV: '
            f'{_e(pt.get("n_pos", "?"))}+ / {_e(pt.get("n_neg", "?"))}- across {_e(pt.get("groups", "?"))} groups.</p>'
        )
        out.append(
            _table(
                ["Scope", "A->A AUROC", "B->B AUROC", "A->B Transfer", "B->A Transfer", "Gap (A->B - B->B)", "Dir cosine"],
                [
                    [
                        "<strong>Overall</strong>",
                        f"{_num(to.get('auroc_a'))} {_ci(to.get('auroc_a_ci'))}",
                        f"{_num(to.get('auroc_b'))} {_ci(to.get('auroc_b_ci'))}",
                        f"{_num(to.get('transfer_a_to_b'))} {_ci(to.get('transfer_a_to_b_ci'))}",
                        f"{_num(to.get('transfer_b_to_a'))} {_ci(to.get('transfer_b_to_a_ci'))}",
                        _signed(to.get("transfer_gap")),
                        _num(to.get("direction_cosine"), 4),
                    ]
                ],
            )
        )
        tr_layers = pt.get("by_layer") or []
        if tr_layers:
            out.append(
                _svg_multi_layer_chart(
                    tr_layers,
                    [
                        ("auroc_a", "A->A", "var(--accent)"),
                        ("auroc_b", "B->B", "var(--accent2)"),
                        ("transfer_a_to_b", "A->B", "var(--reads)"),
                        ("direction_cosine", "Dir cos", "var(--weak)"),
                    ],
                    title="Per-layer probe transfer & DiffMeans direction cosine",
                    y_label="AUROC / Cosine",
                    y_min=0.0,
                    y_max=1.0,
                    ref_line=0.5,
                )
            )
            trows = [
                [
                    _e(r.get("layer", "")),
                    f"{_num(r.get('auroc_a'))} {_ci(r.get('auroc_a_ci'))}",
                    f"{_num(r.get('auroc_b'))} {_ci(r.get('auroc_b_ci'))}",
                    f"{_num(r.get('transfer_a_to_b'))} {_ci(r.get('transfer_a_to_b_ci'))}",
                    f"{_num(r.get('transfer_b_to_a'))} {_ci(r.get('transfer_b_to_a_ci'))}",
                    _signed(r.get("transfer_gap")),
                    _num(r.get("direction_cosine"), 4),
                ]
                for r in tr_layers
            ]
            out.append(_table(["Layer", "A->A", "B->B", "A->B", "B->A", "Gap", "Dir cos"], trows))

    return "".join(out)


def _direction_body(doc: dict[str, Any]) -> str:
    out: list[str] = [_verdict_html(doc.get("verdict")), _warnings_html(doc.get("warnings"))]

    rec = doc.get("recommended_layers") or []
    rec_set = {int(x) for x in rec if isinstance(x, int)}
    rec_html = (
        "".join(f'<span class="pill">layer {_e(l)}</span>' for l in rec)
        if rec
        else '<span class="s-unk">none met threshold</span>'
    )
    best_sub = (
        f"raw AUROC {_num(doc.get('best_raw_auroc'))} / z-scored {_num(doc.get('best_auroc'))}"
        if _is_finite(doc.get("best_raw_auroc"))
        else f"AUROC {_num(doc.get('best_auroc'))}"
    )

    conv = doc.get("layer_index_convention") or doc.get("layer_origin") or "l_out"
    best_app = doc.get("best_applied_layer")
    best_sub_extra = f" (direction.{best_app})" if best_app is not None else ""
    out.append(
        _cards(
            [
                ("Best layer", f"Layer {_e(doc.get('best_layer', '?'))}{_e(best_sub_extra)}", best_sub),
                ("Recommended layers", rec_html, "raw AUROC >= 0.70, CI lo > 0.50, within 0.05 of best"),
                ("Denominator", f"{_e(doc.get('n_pos', '?'))}+ / {_e(doc.get('n_neg', '?'))}-", f"{_e(doc.get('groups', '?'))} groups, {_e(doc.get('folds', '?'))} folds"),
                ("Vector width", _e(doc.get("dim", "?")), f"normalize={_e(doc.get('normalize', True))}, origin={_e(conv)}"),
            ]
        )
    )

    exp = doc.get("export")
    if isinstance(exp, dict) and exp:
        out.append("<h2>Control vector export</h2>")
        erows = [
            ["Path", _e(exp.get("path", ""))],
            ["Format", _e(exp.get("format", "gguf_v3_controlvector"))],
            ["Architecture", _e(exp.get("arch", ""))],
            ["Layer convention", _e(exp.get("layer_index_convention") or exp.get("layer_origin") or conv)],
            ["Measured layers", _e(exp.get("measured_layers", exp.get("layers", "")))],
            ["One-based naming", _e(exp.get("one_based", True))],
            ["Tensor names", _e(", ".join(str(x) for x in (exp.get("tensor_names") or [])))],
            ["Alignment / bytes", f"{_e(exp.get('alignment', 32))} B / {_e(exp.get('bytes', '?'))} bytes"],
        ]
        if exp.get("model_hint"):
            erows.append(["Model hint", _e(exp["model_hint"])])
        if exp.get("layer_count") is not None:
            erows.append(["Layer count", _e(exp["layer_count"])])
        out.append(_table(["Field", "Value"], erows))

    by_layer = doc.get("by_layer") or []
    if by_layer:
        has_raw = any(_is_finite(r.get("raw_auroc")) for r in by_layer if isinstance(r, dict))
        out.append("<h2>Per-layer direction quality</h2>")
        out.append(
            _svg_layer_chart(
                by_layer,
                y_key="raw_auroc" if has_raw else "auroc",
                ci_key="raw_ci" if has_raw else "ci",
                title=(
                    "Held-out raw exported direction AUROC by layer (green = recommended)"
                    if has_raw
                    else "Held-out DiffMeans AUROC by layer (green = recommended)"
                ),
                y_label="Raw AUROC" if has_raw else "AUROC",
                y_min=0.0,
                y_max=1.0,
                ref_line=0.5,
                highlight_layers=rec_set,
            )
        )
        has_paired = any(_is_finite(r.get("paired_share")) for r in by_layer if isinstance(r, dict))
        has_applied = any("applied_layer" in r for r in by_layer if isinstance(r, dict))
        head = (
            ["Measured layer"]
            + (["Applied (.cvec)"] if has_applied else [])
            + (["Raw AUROC (95% CI)", "Z-scored AUROC (95% CI)"] if has_raw else ["AUROC (95% CI)"])
            + ["Balanced acc"]
            + (["Paired share"] if has_paired else [])
            + ["Raw norm", "Status"]
        )
        trows = []
        for r in by_layer:
            lid = int(r["layer"])
            badge = '<span class="pill">recommended</span>' if lid in rec_set else ""
            row = [_e(lid)]
            if has_applied:
                tname = r.get("tensor_name")
                row.append(_e(tname) if tname else '<span class="muted">— (embd)</span>')
            if has_raw:
                row.append(f"{_num(r.get('raw_auroc'))} {_ci(r.get('raw_ci'))}")
            row.extend([f"{_num(r.get('auroc'))} {_ci(r.get('ci'))}", _num(r.get("acc"))])
            if has_paired:
                row.append(_pct(r.get("paired_share")) if _is_finite(r.get("paired_share")) else '<span class="muted">—</span>')
            row.extend([_num(r.get("norm"), 4), badge])
            trows.append(row)
        out.append(_table(head, trows))

    return "".join(out)


def _score_body(doc: dict[str, Any]) -> str:
    out: list[str] = [_verdict_html(doc.get("verdict")), _warnings_html(doc.get("warnings"))]

    reader = doc.get("reader")
    reader_txt = reader.get("reader", str(reader)) if isinstance(reader, dict) else (str(reader) if reader else "probe")
    threshold = doc.get("threshold")
    if threshold is None and isinstance(reader, dict):
        threshold = reader.get("threshold")
    strength = reader.get("strength") if isinstance(reader, dict) and isinstance(reader.get("strength"), dict) else None
    records = doc.get("records") or []
    n_rec = doc.get("n_records", len(records) if isinstance(records, list) else 0)
    counts = doc.get("counts") if isinstance(doc.get("counts"), dict) else {}
    n_groups = doc.get("groups")
    if n_groups is None and strength is not None:
        n_groups = strength.get("groups")

    reader_status = reader.get("status") if isinstance(reader, dict) else None
    scored_val = doc.get("flagged", counts.get("scored", counts.get("flagged", counts.get("reads", "n/a"))))
    cards = [
        ("Scorer", _e(reader_txt), _e(doc.get("point", ""))),
        ("Threshold", _num(threshold, 3) if _is_finite(threshold) else "n/a", f"label: {_e(doc.get('label', ''))}"),
        ("Records scored", _e(scored_val), f"of {_e(n_rec)}" + (f" ({_e(n_groups)} groups)" if n_groups is not None else "")),
    ]
    if reader_status is not None:
        cards.append(("Reader status", _status(reader_status), "probe readability"))
    if strength is not None and _is_finite(strength.get("auroc")):
        cards.append(
            (
                "Held-out AUROC",
                _num(strength.get("auroc")),
                f"{_ci(strength.get('ci'))} ({_e(strength.get('n_records', '?'))} recs)",
            )
        )
    out.append(_cards(cards))

    if counts:
        out.append("<h2>Status breakdown</h2>")
        out.append(_table(["Status", "Records"], [[_status(k), _e(v)] for k, v in counts.items()]))

    if isinstance(records, list) and records:
        out.append("<h2>Scored records</h2>")
        has_pred = any(isinstance(m, dict) and ("predicted" in m or "confidence" in m) for m in records[:50])
        trows = []
        for m in records[:400]:
            if not isinstance(m, dict):
                continue
            status_val = m.get("status")
            note = m.get("text") if m.get("text") else (m.get("why") or "")
            txt = str(note)
            if len(txt) > 100:
                txt = txt[:97] + "..."
            if has_pred:
                pred_txt = _e(m["predicted"]) if m.get("predicted") is not None else '<span class="muted">—</span>'
                conf_txt = _num(m.get("confidence"), 3) if _is_finite(m.get("confidence")) else '<span class="muted">—</span>'
                trows.append(
                    [
                        _e(m.get("id", "")),
                        _e(m.get("group", "")),
                        _num(m.get("score"), 3),
                        pred_txt,
                        conf_txt,
                        _status(status_val) if status_val is not None else "",
                        _e(txt),
                    ]
                )
            else:
                trows.append(
                    [
                        _e(m.get("id", "")),
                        _e(m.get("group", "")),
                        _num(m.get("score"), 3),
                        _status(status_val) if status_val is not None else "",
                        _e(txt),
                    ]
                )
        head = (
            ["Record ID", "Group", "Score", "Predicted", "Confidence", "Status", "Note / Text"]
            if has_pred
            else ["Record ID", "Group", "Score", "Status", "Note / Text"]
        )
        out.append(_table(head, trows))
        if len(records) > 400:
            out.append(f'<p class="muted">Showing first 400 of {len(records)} records; full data is in the JSON block.</p>')

    return "".join(out)


def _header_chips(doc: dict[str, Any]) -> str:
    chips: list[str] = []
    if doc.get("what") == "compare":
        chips.append(f"A: {doc.get('run_a', 'run_a')}")
        chips.append(f"B: {doc.get('run_b', 'run_b')}")
        ma = _fmt_model(doc.get("model_a"))
        mb = _fmt_model(doc.get("model_b"))
        if ma:
            chips.append(f"model A: {ma}")
        if mb and mb != ma:
            chips.append(f"model B: {mb}")
    else:
        if doc.get("run"):
            chips.append(f"run: {doc['run']}")
        m = _fmt_model(doc.get("model"))
        if m:
            chips.append(f"model: {m}")
    for key in ("point", "label", "task"):
        if doc.get(key):
            chips.append(f"{key}: {doc[key]}")
    if doc.get("stamp"):
        chips.append(str(doc["stamp"]))
    return '<div class="meta">' + "".join(f'<span class="chip">{_e(c)}</span>' for c in chips) + "</div>"


def _doctor_body(doc: dict[str, Any]) -> str:
    raw_status = str(doc.get("status") or "").lower()
    if raw_status == "not_checked":
        badge = "NOT_CHECKED"
    else:
        badge = "PASS" if doc.get("ok") else "FAIL"
    nf = doc.get("noise_floor")
    if isinstance(nf, dict):
        nf = nf.get("max_rel")
    nf_txt = f" (noise floor rel={float(nf):.4f})" if _is_finite(nf) else ""
    out = [
        _verdict_html(
            f"Doctor {badge}: {sum(1 for c in doc.get('checks', []) if c.get('ok'))}/{len(doc.get('checks', []))} checks passed{nf_txt}"
        ),
        _warnings_html(doc.get("warnings")),
    ]
    rows = []
    for c in doc.get("checks") or []:
        rows.append([
            _e(c.get("name", "")),
            f'<span class="pill {"s-clear" if c.get("ok") else "s-reads"}">{"PASS" if c.get("ok") else "FAIL"}</span>',
            _e(c.get("detail") or json.dumps({k: v for k, v in c.items() if k not in ("name", "ok")}, default=str)[:180]),
        ])
    if rows:
        out.append("<h2>Invariant checks</h2>" + _table(["Check", "Status", "Detail"], rows))
    return "".join(out)


def _lens_body(doc: dict[str, Any]) -> str:
    match_txt = (
        f" — final top-1 matches logits: {doc.get('final_top1_matches_logits')}"
        if doc.get("final_top1_matches_logits") is not None
        else ""
    )
    out = [
        _verdict_html(
            f"Token {doc.get('token_index')} ({doc.get('token_text', '')!r}) across {len(doc.get('layers', []))} layers{match_txt}"
        )
    ]
    rows = []
    for layer in doc.get("layers") or []:
        top = layer.get("top") or []
        top_str = ", ".join(
            f"{t.get('token', '')!r} ({float(t['prob']):.3f})" if _is_finite(t.get("prob")) else f"{t.get('token', '')!r}"
            for t in top[:3]
        )
        above = bool(layer.get("above_noise"))
        rows.append([
            str(layer.get("layer", "")),
            _e(top_str),
            _num(layer.get("top1_prob"), 3),
            _num(layer.get("noise_top1_prob"), 3),
            f'<span class="pill {"s-clear" if above else "s-unk"}">{"above noise" if above else "noise level"}</span>',
        ])
    if rows:
        out.append("<h2>Per-layer predictions</h2>" + _table(["Layer", "Top-3 tokens", "Top-1 prob", "Noise prob", "Signal"], rows))
    return "".join(out)


def _kv_body(doc: dict[str, Any]) -> str:
    sinks = doc.get("attention_sinks") or {}
    kr = f"{float(sinks['k_ratio']):.2f}" if _is_finite(sinks.get("k_ratio")) else "n/a"
    vr = f"{float(sinks['v_ratio']):.2f}" if _is_finite(sinks.get("v_ratio")) else "n/a"
    out = [
        _verdict_html(
            f"{doc.get('n_tokens', 0)} tokens — KV cache {doc.get('cache_bytes', 0):,} bytes "
            f"({doc.get('bytes_per_token', 0):,} B/tok), sink ratio K={kr}, V={vr}"
        )
    ]
    rows = []
    for r in doc.get("by_layer") or []:
        rows.append([
            str(r.get("layer", "")),
            _num(r.get("k_norm_mean"), 3),
            _num(r.get("v_norm_mean"), 3),
            _num(r.get("k_sink_ratio"), 2),
            _num(r.get("v_sink_ratio"), 2),
        ])
    if rows:
        out.append("<h2>Per-layer KV norms &amp; sinks</h2>" + _table(["Layer", "K norm", "V norm", "K sink", "V sink"], rows))
    return "".join(out)


def _contrast_body(doc: dict[str, Any]) -> str:
    out = [_verdict_html(doc.get("verdict") or "Context contrast report"), _warnings_html(doc.get("warnings"))]
    resid_layers = (doc.get("resid") or {}).get("by_layer") or []
    if resid_layers:
        out.append(
            _svg_multi_layer_chart(
                resid_layers,
                [("cosine", "Cosine", "var(--accent)"), ("rel_drift", "Rel L2 drift", "var(--reads)")],
                title="Residual drift across layers (context A vs context B on identical tokens)",
                y_label="Value",
                y_min=0.0,
                y_max=max(1.0, max((float(r.get("rel_drift", 0.0)) for r in resid_layers if _is_finite(r.get("rel_drift"))), default=1.0)),
                ref_line=None,
            )
        )
    tr = doc.get("transplant")
    if isinstance(tr, dict) and tr.get("ran"):
        shifts = tr.get("shifts") or {}
        trows = []
        for mode in ("transplant", "noise", "zero"):
            m = shifts.get(mode) or {}
            trows.append([
                _e(mode),
                _num(m.get("rel_diff"), 4),
                _num(m.get("kl"), 4),
                _e(str(m.get("top1_changed", ""))),
            ])
        out.append("<h2>KV transplant vs controls</h2>" + _table(["Mode", "Logit rel diff vs clean", "KL vs clean", "Top-1 changed"], trows))
    return "".join(out)


def _steer_body(doc: dict[str, Any]) -> str:
    out = [_verdict_html(doc.get("verdict") or "Steering sweep report"), _warnings_html(doc.get("warnings"))]
    by_s = doc.get("by_strength") or []
    has_probe = any(r.get("target_mean_probe_shift") is not None for r in by_s)
    rows = []
    for r in by_s:
        se = r.get("side_effects") or {}
        lvl = str(r.get("side_effect_level") or se.get("side_effect_level") or "unknown")
        cls = "s-clear" if lvl == "minimal" else ("s-weak" if lvl == "moderate" else "s-reads")
        row = [
            _num(r.get("strength"), 2),
            _num(r.get("target_text_change_rate"), 2),
        ]
        if has_probe:
            row.append(_num(r.get("target_mean_probe_shift"), 4))
        row.extend([
            _num(r.get("target_mean_kl"), 4),
            _num(r.get("target_top1_flip_rate"), 3),
            _num(se.get("mean_kl_from_base"), 4),
            _num(se.get("top1_flip_rate"), 3),
            f'<span class="pill {cls}">{_e(lvl)}</span>',
        ])
        rows.append(row)
    if rows:
        headers = ["Strength", "Target text chg"]
        if has_probe:
            headers.append("Target probe shift")
        headers.extend(["Target KL", "Target flip rate", "Neutral KL", "Neutral flip rate", "Side effects"])
        out.append("<h2>Strength sweep &amp; side-effect meter</h2>" + _table(headers, rows))
    return "".join(out)


def render(doc: dict[str, Any]) -> str:
    """Render an Umbra report dictionary into a self-contained HTML5 page."""
    kind = str(doc.get("what") or doc.get("kind") or "")
    if kind in LEGACY_TYPES:
        return legacy_render(doc)

    title = TITLES.get(kind, f"Umbra report ({kind})" if kind else "Umbra report")
    if kind == "probe":
        body = _probe_body(doc)
    elif kind == "erase":
        body = _erase_section(doc, embedded=False)
    elif kind == "compare":
        body = _compare_body(doc)
    elif kind == "direction":
        body = _direction_body(doc)
    elif kind == "score":
        body = _score_body(doc)
    elif kind == "sensitivity":
        body = _sensitivity_section(doc, embedded=False)
    elif kind == "doctor":
        body = _doctor_body(doc)
    elif kind == "lens":
        body = _lens_body(doc)
    elif kind == "kv":
        body = _kv_body(doc)
    elif kind == "contrast":
        body = _contrast_body(doc)
    elif kind == "steer":
        body = _steer_body(doc)
    else:
        body = _verdict_html(doc.get("verdict")) + _warnings_html(doc.get("warnings"))

    raw_text = json.dumps(doc, indent=2, ensure_ascii=False, default=str)
    if len(raw_text) > _RAW_JSON_LIMIT:
        # never cut a JSON document mid-token: say it is truncated and point to the .json file
        raw_text = (
            raw_text[:_RAW_JSON_LIMIT].rsplit("\n", 1)[0]
            + f"\n... truncated: {len(raw_text):,} characters in all; the full report is the .json file next to this page"
        )
    raw_json = html.escape(raw_text, quote=True)
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>Umbra — {_e(title)}</title><style>{CSS}</style></head>'
        f'<body><main><h1>{_e(title)}</h1>{_header_chips(doc)}{body}'
        f'<details><summary>JSON</summary><pre>{raw_json}</pre></details>'
        f'<footer>Umbra {_e(__version__)}. Offline report: self-contained HTML with no scripts or external assets. '
        f'A probe or erasure result holds only for the tested readers, groups, and tensor point.</footer>'
        f'</main></body></html>'
    )
