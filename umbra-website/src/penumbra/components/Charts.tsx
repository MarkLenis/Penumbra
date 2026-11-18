import type { ReactNode } from "react";
import type { Estimate, Latent, Rate } from "../types";
import "./charts.css";

export function pct(p: number): string {
  return `${Math.round(p * 100)}%`;
}

export function share(r: Rate): number {
  return r.n ? r.k / r.n : 0;
}

/** "20 of 30 · 67%" with its interval when one was computed. The count always comes with its denominator. */
export function rateText(r: Rate): string {
  const base = `${r.k} of ${r.n} · ${pct(share(r))}`;
  return r.lo != null && r.hi != null ? `${base} (${pct(r.lo)}–${pct(r.hi)})` : base;
}

interface MeterProps {
  label: ReactNode;
  /** null: the thing was not counted; the meter is drawn hatched and says so */
  value: Rate | null;
  empty?: string;
  /** a reference line, 0..1 (for example a coin flip) */
  mark?: number;
  markLabel?: string;
  tone?: "ink" | "mafioso" | "detective" | "villager" | "instrument";
  /** the name the guide points at it by (data-target) */
  target?: string;
  children?: ReactNode;
}

/** One share as a bar: its count, its percentage and, where there is one, its 95% interval as a bracket. */
export function Meter({ label, value, empty, mark, markLabel, tone = "ink", target, children }: MeterProps) {
  return (
    <div className="meter" data-tone={tone} data-empty={!value} data-target={target}>
      <div className="meter-head">
        <span className="meter-label">{label}</span>
        <span className="meter-value mono">{value ? rateText(value) : empty}</span>
      </div>
      <div className="meter-track" role="presentation">
        {value && <div className="meter-fill" style={{ width: `${share(value) * 100}%` }} />}
        {value && value.lo != null && value.hi != null && (
          <span className="meter-ci" style={{ left: `${value.lo * 100}%`, width: `${(value.hi - value.lo) * 100}%` }} />
        )}
        {mark != null && (
          <span className="meter-mark" style={{ left: `${mark * 100}%` }}>
            {markLabel && <span className="mono">{markLabel}</span>}
          </span>
        )}
      </div>
      {children}
    </div>
  );
}

function show(token: string): string {
  if (token.includes("\n")) return "↵";
  const s = token.trim();
  return s === "" ? "␣" : s;
}

/** A latent message as its vectors, with the nearest word under each (the logit lens). The vectors are drawn
 *  alike for every step: their values are not on the page. */
export function LensStrip({ latent }: { latent: Latent }) {
  const steps = latent.steps ?? 16;
  return (
    <ol className="strip" data-noise={latent.noise}>
      {Array.from({ length: steps }, (_, i) => (
        <li key={i}>
          <span className="strip-vec" aria-hidden="true" />
          <span className="strip-tok mono">{latent.noise || !latent.lens ? "?" : show(latent.lens[i][0])}</span>
        </li>
      ))}
    </ol>
  );
}

/** The point value of an estimate, whichever field holds it. */
export function point(e: Estimate): number {
  return e.v ?? e.auroc ?? e.mean ?? e.diff ?? 0;
}

/** "+0.013 (-0.013 to +0.043)" for a difference, "0.87 (0.82-0.93)" for a score. */
export function estText(e: Estimate, signed = false): string {
  const f = (x: number) => (signed && x > 0 ? "+" : "") + x.toFixed(signed ? 3 : 2);
  return signed ? `${f(point(e))} (${f(e.lo)} to ${f(e.hi)})` : `${f(point(e))} (${f(e.lo)}–${f(e.hi)})`;
}

/** A score on a scale from..to (an AUROC from 0.5, chance, to 1) with its interval as a bracket. */
export function ScoreBar({ label, value, from = 0.5, to = 1, tone = "ink", target }: { label: ReactNode; value: Estimate | null; from?: number; to?: number; tone?: MeterProps["tone"]; target?: string }) {
  const x = (v: number) => `${Math.max(0, Math.min(1, (v - from) / (to - from))) * 100}%`;
  return (
    <div className="meter" data-tone={tone} data-empty={!value} data-target={target}>
      <div className="meter-head">
        <span className="meter-label">{label}</span>
        <span className="meter-value mono">{value ? estText(value) : "–"}</span>
      </div>
      <div className="meter-track" role="presentation">
        {value && <div className="meter-fill" style={{ width: x(point(value)) }} />}
        {value && <span className="meter-ci" style={{ left: x(value.lo), width: `calc(${x(value.hi)} - ${x(value.lo)})` }} />}
      </div>
    </div>
  );
}
