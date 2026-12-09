// The Spotlight tour (plan v2.1, 4.2), after the round-4 shell (Umbra.dc.html): the page dims around the
// element to click, a card explains it, and clicking that element (or Next) moves on. Steps live in tour.json, numbers
// come from the demo pack (data/derive.ts tourVars), so the texts never carry a number of their own.
// The live guide (tour.json, "guide") walks the same story on the loaded model: nothing dims, the control is outlined,
// a card docked in the corner says what to do, the person presses the buttons and Next moves on.
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { RefObject } from "react";
import steps from "./tour.json";

export interface Step {
  screen: string;
  target: string;
  context: string | null;
  title: string;
  text: string;
  hint: string;
}

export const STEPS = steps.steps as Step[];
const STEPS_RECORDED = STEPS;
export const GUIDE = steps.guide as Step[];

type Box = [number, number, number, number];

export function fill(s: string, vars: Record<string, string>) {
  return s.replace(/\{([a-z_]+)\}/g, (m, k: string) => vars[k] ?? m);
}

export function Tour({
  root,
  step,
  vars,
  onStep,
  onClose,
  guide = false,
}: {
  root: RefObject<HTMLDivElement | null>;
  step: number;
  vars: Record<string, string>;
  onStep: (n: number) => void;
  onClose: () => void;
  guide?: boolean;
}) {
  const STEPS = guide ? GUIDE : STEPS_RECORDED;
  const st = STEPS[step - 1];
  const [folded, setFolded] = useState(false);
  const cardRef = useRef<HTMLDivElement>(null);
  const [geo, setGeo] = useState<{ r: Box | null; c: Box | null; w: number; h: number }>({ r: null, c: null, w: 0, h: 0 });
  const last = useRef("");
  const scrolled = useRef(0);

  // Esc closes; a click on the target (capture phase, so the screen still gets it) moves to the next step.
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    const c = (e: MouseEvent) => {
      const el = root.current?.querySelector(`[data-tour="${st.target}"]`);
      if (!guide && el && el.contains(e.target as Node) && step < STEPS.length) window.setTimeout(() => onStep(step + 1), 80);
    };
    window.addEventListener("keydown", k);
    document.addEventListener("click", c, true);
    return () => {
      window.removeEventListener("keydown", k);
      document.removeEventListener("click", c, true);
    };
  }, [root, st, step, onStep, onClose, guide, STEPS.length]);

  // Measure every frame: screens lay out, charts resize, the drawer slides in.
  useLayoutEffect(() => {
    let raf = 0;
    const tick = () => {
      const R = root.current;
      if (R) {
        const rr = R.getBoundingClientRect();
        const box = (a: string | null): Box | null => {
          if (!a) return null;
          const el = R.querySelector(`[data-tour="${a}"]`);
          if (!el) return null;
          const b = el.getBoundingClientRect();
          if (!b.width) return null;
          return [Math.round(b.left - rr.left), Math.round(b.top - rr.top), Math.round(b.width), Math.round(b.height)];
        };
        const tgt = R.querySelector(`[data-tour="${st.target}"]`);
        if (tgt && scrolled.current !== step) {
          scrolled.current = step;
          for (let q = tgt.parentElement; q && q !== R; q = q.parentElement) {
            const oy = getComputedStyle(q).overflowY;
            if ((oy === "auto" || oy === "scroll") && q.scrollHeight > q.clientHeight + 2) {
              const pr = q.getBoundingClientRect();
              const er = tgt.getBoundingClientRect();
              if (er.bottom > pr.bottom - 24 || er.top < pr.top + 8) {
                const cEl = st.context ? R.querySelector(`[data-tour="${st.context}"]`) : null;
                const cr = cEl?.getBoundingClientRect();
                let d = er.bottom - pr.bottom + pr.height * 0.3;
                // a target taller than the pane shows its top, where its rows start
                if (er.top < pr.top + 8 || er.height > pr.height * 0.7) d = er.top - pr.top - 24;
                // keep the context box in view when both fit; the target itself always comes fully into view
                else if (cr && cEl && q.contains(cEl)) d = Math.max(Math.min(d, cr.top - pr.top - 8), er.bottom - pr.bottom + 24);
                q.scrollTop += d;
              }
              break;
            }
          }
        }
        const r = box(st.target);
        const c = box(st.context);
        const key = JSON.stringify([r, c, R.offsetWidth, R.offsetHeight]);
        if (key !== last.current) {
          last.current = key;
          setGeo({ r, c, w: R.offsetWidth, h: R.offsetHeight });
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [root, st, step]);

  const r: Box = geo.r ?? [-40, -40, 0, 0];
  const c = geo.r ? geo.c : null;
  let U: Box = [...r];
  let sepCtx = false;
  if (c) {
    const u: Box = [Math.min(r[0], c[0]), Math.min(r[1], c[1]), 0, 0];
    u[2] = Math.max(r[0] + r[2], c[0] + c[2]) - u[0];
    u[3] = Math.max(r[1] + r[3], c[1] + c[3]) - u[1];
    if (u[2] * u[3] <= 3 * (r[2] * r[3] + c[2] * c[3])) U = u;
    else sepCtx = true;
  }
  const cw = 340;
  const ch = 250;
  const top0 = 56;
  const bot0 = geo.h - 34;
  const W = geo.w;
  const hit = (x: number, y: number, b: Box | null) => !!b && x < b[0] + b[2] + 8 && x + cw > b[0] - 8 && y < b[1] + b[3] + 8 && y + ch > b[1] - 8;
  const cx = (x: number) => Math.max(12, Math.min(W - cw - 12, x));
  const cy = (y: number) => Math.max(top0, Math.min(bot0 - ch, y));
  const cands: [number, number][] = [
    [U[0] + U[2] + 16, U[1]],
    [U[0] - 16 - cw, U[1]],
    [r[0], U[1] - ch - 16],
    [r[0], U[1] + U[3] + 16],
    [r[0] + r[2] + 16, r[1]],
    [r[0] - 16 - cw, r[1]],
    [r[0], r[1] - ch - 16],
    [r[0], r[1] + r[3] + 16],
  ];
  let pick: [number, number] | null = null;
  for (const [x0, y0] of cands) {
    const x = cx(x0);
    const y = cy(y0);
    if (!hit(x, y, r) && !hit(x, y, U) && !(sepCtx && hit(x, y, c))) {
      pick = [x, y];
      break;
    }
  }
  if (!pick && c) {
    const cb = c[1] + c[3] + 16;
    const rt = r[1] - ch - 16;
    const xr = W - cw - 12;
    const extra: [number, number][] = [[r[0], cb], [xr, cb], [12, cb], [r[0], rt], [xr, rt], [12, rt], [c[0] + c[2] + 16, r[1]], [c[0] - 16 - cw, r[1]], [xr, top0], [12, top0], [xr, bot0 - ch], [12, bot0 - ch]];
    for (const [x0, y0] of extra) {
      const x = cx(x0);
      const y = cy(y0);
      if (!hit(x, y, r) && !hit(x, y, c)) {
        pick = [x, y];
        break;
      }
    }
  }
  if (!pick)
    for (const [x0, y0] of cands) {
      const x = cx(x0);
      const y = cy(y0);
      if (!hit(x, y, r)) {
        pick = [x, y];
        break;
      }
    }
  const [px, py] = pick ?? [12, top0];
  const pad = 6;
  const hole = sepCtx ? r : U;
  const segs = fill(st.text, {}).split(/(\{[a-z_]+\})/).filter(Boolean);

  const next = () => {
    if (step === STEPS.length) return onClose();
    if (guide) return onStep(step + 1);
    const el = root.current?.querySelector<HTMLElement>(`[data-tour="${st.target}"]`);
    if (el) el.click();
    else onStep(step + 1);
  };
  const card = (
    <>
      <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
        <span style={{ font: "600 11.5px/1 var(--mono)", color: "var(--ink-2)" }}>
          {step} / {STEPS.length}
        </span>
        <div style={{ display: "flex", gap: 3, flex: 1 }}>
          {STEPS.map((_, k) => (
            <span key={k} style={{ flex: 1, height: 3, borderRadius: 2, background: k < step ? "var(--ink)" : "var(--line)" }} />
          ))}
        </div>
        {guide ? (
          <button style={{ fontSize: 12.5, color: "var(--ink-4)" }} onClick={() => setFolded(!folded)} aria-expanded={!folded}>
            {folded ? "Show" : "Hide"}
          </button>
        ) : null}
        <button style={{ fontSize: 12.5, color: "var(--ink-4)" }} onClick={onClose}>
          {guide ? "Close" : "Skip"}
        </button>
      </div>
      <span style={{ fontSize: 16, fontWeight: 600, lineHeight: 1.3 }}>{fill(st.title, vars)}</span>
      {folded ? null : (
        <>
          <span style={{ fontSize: 13.5, lineHeight: 1.6, color: "var(--ink-2)" }}>
            {segs.map((g, i) => {
              const m = /^\{([a-z_]+)\}$/.exec(g);
              return m ? (
                <span key={i} className="ph">
                  {vars[m[1]] ?? g}
                </span>
              ) : (
                <span key={i}>{g}</span>
              );
            })}
          </span>
          <span style={{ fontSize: 12.5, fontWeight: 600 }}>{st.hint}</span>
        </>
      )}
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <span style={{ fontSize: 11.5, color: "var(--ink-4)" }}>Esc to close</span>
        <span style={{ flex: 1 }} />
        <button className="ul-btn sm" style={{ opacity: step > 1 ? 1 : 0.4 }} disabled={step === 1} onClick={() => onStep(step - 1)}>
          Back
        </button>
        <button className="ul-btn-p" style={{ height: 30 }} onClick={next}>
          {step === STEPS.length ? "Finish" : "Next"}
        </button>
      </div>
    </>
  );
  if (guide) {
    // Docked in a corner the control is not in: bottom right, else bottom left, else top right.
    const gw = 320;
    const gh = cardRef.current?.offsetHeight ?? 260;
    const corners: [number, number][] = [
      [geo.w - gw - 16, geo.h - gh - 44],
      [16, geo.h - gh - 44],
      [geo.w - gw - 16, 56],
      [16, 56],
    ];
    const free = (x: number, y: number) => [r, c].every((b) => !geo.r || !b || x > b[0] + b[2] + 8 || x + gw < b[0] - 8 || y > b[1] + b[3] + 8 || y + gh < b[1] - 8);
    const [gx, gy] = corners.find(([x, y]) => free(x, y)) ?? corners[0];
    return (
      <div className="ul-tour ul-guide" data-step={step}>
        {geo.r ? <div className="ul-guide-ring" style={{ left: r[0] - 4, top: r[1] - 4, width: r[2] + 8, height: r[3] + 8 }} /> : null}
        {geo.r && c ? <div className="ul-guide-ctx" style={{ left: c[0] - 4, top: c[1] - 4, width: c[2] + 8, height: c[3] + 8 }} /> : null}
        <div ref={cardRef} className="ul-tour-card ul-guide-card" role="dialog" aria-label={"Guide, step " + step} style={{ left: gx, top: gy, width: gw }}>
          {card}
        </div>
      </div>
    );
  }
  return (
    <div className="ul-tour" data-step={step}>
      <div className="ul-tour-hole" style={{ left: hole[0] - pad, top: hole[1] - pad, width: hole[2] + 2 * pad, height: hole[3] + 2 * pad }} />
      {sepCtx && c ? <div className="ul-tour-ctx" style={{ left: c[0] - pad, top: c[1] - pad, width: c[2] + 2 * pad, height: c[3] + 2 * pad }} /> : null}
      <div className="ul-tour-ring" style={{ left: r[0] - 3, top: r[1] - 3, width: r[2] + 6, height: r[3] + 6 }} />
      <div className="ul-tour-card" role="dialog" aria-label={"Tour, step " + step} style={{ left: px, top: py, width: cw }}>
        {card}
      </div>
    </div>
  );
}
