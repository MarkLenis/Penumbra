// One chart for every screen, after the designer's chart spec (handoff/chart-spec.md): straight segments between
// measured points, a 95% CI band, controls drawn on the plot with their labels on the plot, mono ticks. Lines are an
// SVG in a 0..1000 box stretched over the plot (strokes keep their width); dots, rings and labels are HTML placed in
// per cent, so they stay round and crisp at every width.
import { useRef, useState } from "react";
import type { KeyboardEvent, ReactNode } from "react";

export interface Series {
  ys: (number | null)[];
  xs?: number[];
  color?: string;
  width?: number;
  dash?: "dashed" | "dotted";
  dots?: boolean;
  lo?: (number | null)[];
  hi?: (number | null)[];
  label?: ReactNode;
}

export interface HLine {
  y: number;
  dash?: "dashed" | "dotted";
  color?: string;
  label?: ReactNode;
}

export interface HBand {
  y0: number;
  y1: number;
  fill?: string;
  hatch?: boolean;
  label?: ReactNode;
  labelAt?: "top" | "bottom";
}

export interface XBand {
  x0: number;
  x1: number;
  fill: string;
  label?: ReactNode;
}

export interface VLine {
  x: number;
  dash?: "dashed" | "dotted";
  color?: string;
  label?: ReactNode;
}

export interface ChartProps {
  height: number;
  x: [number, number];
  y: [number, number];
  yTicks: number[];
  yFmt?: (v: number) => string;
  xTicks: [number, string][];
  minorX?: number[];
  series: Series[];
  hlines?: HLine[];
  hbands?: HBand[];
  xbands?: XBand[];
  vlines?: VLine[];
  rings?: { x: number; y: number; label?: ReactNode }[];
  /** Selected x: an ink line from the gutter to the baseline and a pill label in the gutter. */
  selected?: number;
  selectedLabel?: ReactNode;
  /** The x values a click or an arrow key can select; defaults to the first series' x. */
  pickXs?: number[];
  onPick?: (x: number) => void;
  tip?: (x: number) => ReactNode;
  right?: number;
  left?: number;
  gutter?: number;
  ariaLabel: string;
  tour?: string;
}

const DASH = { dashed: "5 4", dotted: "1.5 3.5" };

export function Chart(p: ChartProps) {
  const left = p.left ?? 44;
  const right = p.right ?? 140;
  const gutter = p.gutter ?? 30;
  const bottom = 26;
  const [hx, setHx] = useState<number | null>(null);
  const box = useRef<HTMLDivElement>(null);
  // A one-point domain (a point read once, not per layer) is widened so the scale stays finite.
  const [x0, x1] = p.x[1] > p.x[0] ? p.x : [p.x[0] - 0.5, p.x[0] + 0.5];
  const [y0, y1] = p.y;
  const fx = (v: number) => ((v - x0) / (x1 - x0)) * 100;
  const fy = (v: number) => (1 - (Math.min(Math.max(v, y0), y1) - y0) / (y1 - y0)) * 100;
  const sx = (v: number) => fx(v) * 10;
  const sy = (v: number) => fy(v) * 10;
  const xsOf = (s: Series) => s.xs ?? s.ys.map((_, i) => i);
  const picks = p.pickXs ?? (p.series[0] ? xsOf(p.series[0]) : []);

  const nearest = (clientX: number) => {
    const el = box.current;
    if (!el || !picks.length) return null;
    const r = el.getBoundingClientRect();
    const v = x0 + ((clientX - r.left) / r.width) * (x1 - x0);
    let best = picks[0];
    for (const c of picks) if (Math.abs(c - v) < Math.abs(best - v)) best = c;
    return best;
  };
  const key = (e: KeyboardEvent) => {
    if (!p.onPick || p.selected === undefined) return;
    const i = picks.indexOf(p.selected);
    const to = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: picks.length - 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    p.onPick(picks[Math.max(0, Math.min(picks.length - 1, to))]);
  };

  const path = (xs: number[], ys: (number | null)[]) => {
    let d = "";
    let pen = false;
    ys.forEach((y, i) => {
      if (y === null || Number.isNaN(y)) {
        pen = false;
        return;
      }
      d += (pen ? "L" : "M") + sx(xs[i]).toFixed(1) + " " + sy(y).toFixed(1);
      pen = true;
    });
    return d;
  };
  const band = (xs: number[], lo: (number | null)[], hi: (number | null)[]) => {
    const idx = xs.map((_, i) => i).filter((i) => lo[i] !== null && hi[i] !== null);
    if (idx.length < 2) return "";
    const up = idx.map((i) => sx(xs[i]).toFixed(1) + " " + sy(hi[i] as number).toFixed(1));
    const dn = idx
      .slice()
      .reverse()
      .map((i) => sx(xs[i]).toFixed(1) + " " + sy(lo[i] as number).toFixed(1));
    return "M" + up.join("L") + "L" + dn.join("L") + "Z";
  };

  const fmt = p.yFmt ?? ((v: number) => v.toFixed(1));
  return (
    <div style={{ position: "relative", height: gutter + p.height + bottom }} data-tour={p.tour}>
      <div className="ul-yt" style={{ top: gutter, height: p.height, width: left }}>
        {p.yTicks.map((t) => (
          <span key={t} style={{ top: fy(t) + "%" }}>
            {fmt(t)}
          </span>
        ))}
      </div>
      <div className="ul-xt" style={{ left, right, height: bottom }}>
        {p.xTicks.map(([v, l]) => (
          <span key={v} style={{ left: fx(v) + "%" }}>
            {l}
          </span>
        ))}
      </div>
      <div
        ref={box}
        className="ul-plot"
        style={{ left, right, top: gutter, height: p.height, cursor: p.onPick ? "pointer" : "default" }}
        tabIndex={p.onPick ? 0 : -1}
        role={p.onPick ? "slider" : "img"}
        aria-label={p.ariaLabel}
        aria-valuenow={p.onPick ? p.selected : undefined}
        onKeyDown={key}
        onMouseMove={(e) => setHx(nearest(e.clientX))}
        onMouseLeave={() => setHx(null)}
        onClick={(e) => {
          const v = nearest(e.clientX);
          if (v !== null) p.onPick?.(v);
        }}
      >
        {p.xbands?.map((b, i) => (
          <div key={"xb" + i} style={{ position: "absolute", top: 0, bottom: 0, left: fx(b.x0) + "%", width: fx(b.x1) - fx(b.x0) + "%", background: b.fill }}>
            {b.label ? <span style={{ position: "absolute", top: 4, left: 6, font: "400 11px/1.2 var(--sans)", color: "var(--ink-2)", whiteSpace: "nowrap" }}>{b.label}</span> : null}
          </div>
        ))}
        {p.hbands?.map((b, i) => (
          <div
            key={"hb" + i}
            className={b.hatch ? "ul-hatch" : undefined}
            style={{ position: "absolute", left: 0, right: 0, top: fy(b.y1) + "%", height: fy(b.y0) - fy(b.y1) + "%", background: b.hatch ? undefined : b.fill }}
          >
            {b.label ? (
              <span
                style={{
                  position: "absolute",
                  left: 8,
                  ...(b.labelAt === "bottom" ? { bottom: 3 } : { top: 3 }),
                  padding: "0 5px",
                  background: b.hatch ? "var(--paper)" : "transparent",
                  font: "400 11px/1.3 var(--sans)",
                  color: "var(--ink-2)",
                  whiteSpace: "nowrap",
                }}
              >
                {b.label}
              </span>
            ) : null}
          </div>
        ))}
        {p.yTicks.map((t) => (t === y0 ? null : <div key={"g" + t} className="ul-grid" style={{ top: fy(t) + "%" }} />))}
        <div className="ul-base" />
        {p.minorX?.map((v) => <div key={"m" + v} style={{ position: "absolute", bottom: -4, left: fx(v) + "%", height: 4, borderLeft: "1px solid var(--axis)" }} />)}
        <svg viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true">
          {p.series.map((s, i) => (s.lo && s.hi ? <path key={"b" + i} d={band(xsOf(s), s.lo, s.hi)} fill="rgba(28,27,25,0.08)" /> : null))}
          {p.hlines?.map((h, i) => (
            <line key={"h" + i} x1="0" x2="1000" y1={sy(h.y)} y2={sy(h.y)} stroke={h.color ?? "var(--ctl)"} strokeWidth="1" strokeDasharray={h.dash ? DASH[h.dash] : undefined} vectorEffect="non-scaling-stroke" />
          ))}
          {p.vlines?.map((v, i) => (
            <line key={"v" + i} x1={sx(v.x)} x2={sx(v.x)} y1="0" y2="1000" stroke={v.color ?? "var(--ink-3)"} strokeWidth="1.2" strokeDasharray={v.dash ? DASH[v.dash] : undefined} vectorEffect="non-scaling-stroke" />
          ))}
          {p.series.map((s, i) => (
            <path
              key={"s" + i}
              d={path(xsOf(s), s.ys)}
              fill="none"
              stroke={s.color ?? "var(--ink)"}
              strokeWidth={s.width ?? 1.6}
              strokeLinejoin="miter"
              strokeDasharray={s.dash ? DASH[s.dash] : undefined}
              vectorEffect="non-scaling-stroke"
            />
          ))}
        </svg>
        {p.series.map((s, i) =>
          s.dots === false
            ? null
            : xsOf(s).map((x, j) =>
                s.ys[j] === null ? null : <i key={"d" + i + "-" + j} className="ul-pt" style={{ left: fx(x) + "%", top: fy(s.ys[j] as number) + "%", background: s.color ?? "var(--ink)" }} />,
              ),
        )}
        {p.rings?.map((r, i) => <i key={"r" + i} className="ul-ring" style={{ left: fx(r.x) + "%", top: fy(r.y) + "%" }} />)}
        {p.rings?.map((r, i) =>
          r.label ? (
            <span
              key={"rl" + i}
              style={{
                position: "absolute",
                top: `calc(${fy(r.y)}% ${fy(r.y) < 30 ? "+ 10px" : "- 26px"})`,
                left: fx(r.x) + "%",
                transform: fx(r.x) > 70 ? "translateX(-100%)" : fx(r.x) < 20 ? "none" : "translateX(-50%)",
                padding: "0 5px",
                background: "var(--paper)",
                font: "500 12px/1.4 var(--mono)",
                fontStretch: "87.5%",
                whiteSpace: "nowrap",
                pointerEvents: "none",
              }}
            >
              {r.label}
            </span>
          ) : null,
        )}
        {p.vlines?.map((v, i) =>
          v.label ? (
            <span key={"vl" + i} style={{ position: "absolute", top: 4, left: `calc(${fx(v.x)}% + 6px)`, padding: "0 4px", background: "var(--paper)", font: "400 11px/1.3 var(--mono)", fontStretch: "87.5%", color: "var(--ink-2)", whiteSpace: "nowrap" }}>
              {v.label}
            </span>
          ) : null,
        )}
        {p.selected !== undefined ? <div className="ul-vline" style={{ left: fx(p.selected) + "%", top: -gutter + 22 }} /> : null}
        {hx !== null && hx !== p.selected ? <div className="ul-vline" style={{ left: fx(hx) + "%", borderLeft: "1px solid var(--nc)" }} /> : null}
        {hx !== null && p.tip ? (
          <div className="ul-tip" style={fx(hx) > 60 ? { right: `calc(${100 - fx(hx)}% + 12px)` } : { left: `calc(${fx(hx)}% + 12px)` }}>
            {p.tip(hx)}
          </div>
        ) : null}
      </div>
      {p.selected !== undefined && p.selectedLabel ? (
        <div style={{ position: "absolute", top: 0, left: `calc(${left}px + (100% - ${left + right}px) * ${fx(p.selected) / 100})`, transform: "translateX(-50%)", font: "600 12.5px/22px var(--mono)", fontStretch: "87.5%", whiteSpace: "nowrap" }}>
          {p.selectedLabel}
        </div>
      ) : null}
      <div style={{ position: "absolute", top: gutter, height: p.height, right: 0, width: right - 12 }}>
        {stackLabels(
          [
            ...p.series.flatMap((s) => {
              const last = [...s.ys].reverse().find((v) => v !== null);
              return s.label && last !== undefined && last !== null ? [{ label: s.label, y: last, series: true }] : [];
            }),
            ...(p.hlines ?? []).map((h) => ({ label: h.label, y: h.y, series: false })),
          ],
          fy,
        ).map(([h, top], i) =>
          h.series ? (
            <span key={"rl" + i} style={{ position: "absolute", left: 0, top: top + "%", transform: "translateY(-50%)", fontSize: 12.5, fontWeight: 500, whiteSpace: "nowrap" }}>
              {h.label}
            </span>
          ) : (
            <span key={"rl" + i} style={{ position: "absolute", left: 0, top: top + "%", transform: "translateY(-50%)", font: "400 11.5px/1.2 var(--sans)", color: "var(--ink-2)", whiteSpace: "nowrap" }}>
              {h.label}
            </span>
          ),
        )}
      </div>
    </div>
  );
}

/** Right-edge labels of the series and the control lines, pushed apart so two close ones do not print on each other. */
function stackLabels<T extends { label?: ReactNode; y: number }>(hs: T[], fy: (v: number) => number): [T, number][] {
  const out = hs
    .filter((h) => h.label)
    .map((h) => [h, fy(h.y)] as [T, number])
    .sort((a, b) => a[1] - b[1]);
  for (let i = 1; i < out.length; i++) if (out[i][1] - out[i - 1][1] < 6.5) out[i][1] = out[i - 1][1] + 6.5;
  return out;
}

export const layerTicks = (n: number): [number, string][] => {
  const t: [number, string][] = [];
  for (let l = 0; l < n; l += 5) t.push([l, "L" + l]);
  if (t[t.length - 1][0] !== n - 1) t.push([n - 1, "L" + (n - 1)]);
  if (t.length > 1 && t[t.length - 1][0] - t[t.length - 2][0] < 3) t.splice(t.length - 2, 1);
  return t;
};
export const range = (n: number) => Array.from({ length: n }, (_, i) => i);

/** The small range bar of "Against controls": the control's CI as a line, its value as a dot, the probe as a ring. */
export function MiniRange({ lo, hi, v, probe, dom = [0.4, 1] }: { lo: number; hi: number; v: number; probe?: number; dom?: [number, number] }) {
  const f = (x: number) => ((Math.min(Math.max(x, dom[0]), dom[1]) - dom[0]) / (dom[1] - dom[0])) * 100 + "%";
  return (
    <div style={{ position: "relative", height: 14 }}>
      <div style={{ position: "absolute", left: 0, right: 0, top: 7, height: 1, background: "var(--row)" }} />
      <div style={{ position: "absolute", left: f(lo), width: `calc(${f(hi)} - ${f(lo)})`, top: 6, height: 2, background: "#c7c7cc", borderRadius: 1 }} />
      <i className="ul-pt" style={{ left: f(v), top: 7, background: "var(--ctl)", width: 7, height: 7 }} />
      {probe !== undefined ? <i className="ul-ring" style={{ left: f(probe), top: 7, width: 9, height: 9, boxShadow: "0 0 0 1.6px var(--ink)" }} /> : null}
    </div>
  );
}
