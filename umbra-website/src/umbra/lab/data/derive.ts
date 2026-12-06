// Numbers the screens and the tour both read from a pack, computed in one place so they always agree.
import type { Pack, Steering, Lens } from "./types";

export type Severity = "minimal" | "moderate" | "high";

export function severity(s: Steering, i: number): Severity {
  if (s.levels?.[i]) return s.levels[i];
  const kl = s.neutral_kl[i];
  const facts = s.facts_flipped[i];
  if (kl >= s.severity.moderate_below) return "high";
  if (kl >= s.severity.minimal_below || facts >= s.severity.facts_moderate) return "moderate";
  return "minimal";
}

export const strengthText = (v: number) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(1);

/** The first layer whose lens puts the target token above a random vector of the same norm. */
export function emergeLayer(l: Lens): number | null {
  const i = l.rows.findIndex((r) => r.p_target > r.noise && r.tok.trim() === l.target.trim());
  return i < 0 ? null : i;
}

export function readerAt(p: Pack, key: string, name: string, layer: number) {
  const pr = p.probes.find((x) => x.key === key);
  return pr?.readers?.find((r) => r.name === name)?.by_layer[layer] ?? null;
}

/** The values the tour's {placeholders} take, from the pack on screen. Missing values stay as their placeholder. */
export function tourVars(p: Pack): Record<string, string> {
  const v: Record<string, string> = {};
  if (p.model) v.model = `${p.model.name} ${p.model.quant}`;
  if (p.doctor) {
    v.checks_passed = String(p.doctor.passed);
    v.checks_total = String(p.doctor.total);
    v.noise_floor = p.doctor.noise_floor.toFixed(3);
  }
  const ins = p.inspector;
  if (ins) {
    v.token = ins.tokens[ins.selected]?.t.trim() ?? "";
    const lens = ins.lens[String(ins.selected)];
    const e = lens ? emergeLayer(lens) : null;
    if (e !== null) v.emerge_layer = String(e);
  }
  const pr = p.probes[0];
  if (pr && pr.best_layer !== undefined && pr.curve) {
    v.best_layer = String(pr.best_layer);
    v.label = pr.label;
    v.auroc = pr.curve[pr.best_layer].toFixed(3);
    const lin = readerAt(p, pr.key, "Logistic L2", pr.best_layer);
    const rbf = readerAt(p, pr.key, "RBF SVM", pr.best_layer);
    if (lin?.leace) v.linear_after = lin.leace.auroc.toFixed(2);
    if (rbf?.leace) v.rbf_after = rbf.leace.auroc.toFixed(2);
  }
  const c = p.compare;
  if (c) {
    v.quant = c.quant_b;
    v.quant_ref = c.quant_a;
    if (c.tracks_until !== null) v.drift_from = String(c.tracks_until);
    const cos = Object.values(c.by_point)[0]?.cosine ?? [];
    if (cos.length) {
      const w = cos.indexOf(Math.min(...cos));
      v.worst_layer = String(w);
      v.worst_cosine = cos[w].toFixed(3);
    }
    const L = pr?.best_layer ?? c.direction_cosine?.layer ?? 0;
    const t = c.transfer.a_to_b[L];
    if (t) v.transfer_auroc = t.v.toFixed(3);
  }
  const s = p.steering;
  if (s) {
    const ok = okStrength(s);
    if (ok !== null) v.strength_ok = strengthText(s.strengths[ok]);
    // The weakest positive push that changes the answer, whatever its side effects: a recorded sweep may have no
    // strength that changes the answer and keeps the neutral prompts untouched.
    const first = s.strengths.findIndex((x, i) => x > 0 && s.top1_flips[i] > 0);
    if (first >= 0) {
      v.strength_first = strengthText(s.strengths[first]);
      v.severity_first = severity(s, first);
    }
    const hi = s.strengths.length - 1;
    v.strength_high = strengthText(s.strengths[hi]);
    v.severity_high = severity(s, hi);
  }
  return v;
}

/** The strongest push at or below the knee that changes the answer and keeps the side effects minimal. */
export function okStrength(s: Steering): number | null {
  let best: number | null = null;
  s.strengths.forEach((x, i) => {
    if (x > 0 && (s.knee === null || x <= s.knee) && s.top1_flips[i] > 0 && severity(s, i) === "minimal") best = i;
  });
  return best;
}

/** The first sentence of a backend summary, for a headline: a period inside a name (resid.last, 0.95) does not end it. */
export function firstSentence(s: string): string {
  const m = /^(.+?[.!?])(?=\s+[A-Z(]|\s*$)/s.exec(s.trim());
  return m ? m[1] : s;
}
