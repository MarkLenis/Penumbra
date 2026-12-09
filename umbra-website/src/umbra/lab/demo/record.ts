// Records the demo pack from a running `umbra serve` (plan v2.1, 4.2; issue #173). It makes the same calls the
// interface makes in live mode and builds the pack with the same functions (data/live.ts), so a recorded pack draws
// exactly as the live screens would. Run it through record.mjs, which bundles this file for Node.
import { contrastView, compareView, doctor as doctorView, inspect, lens, loadLive, loadModel, probeShade, probeView, steeringView } from "../data/live";
import { get, post } from "../data/source";
import type { Health } from "../data/source";
import type { Inspector, Machine, Pack } from "../data/types";

/* eslint-disable @typescript-eslint/no-explicit-any */
type J = any;

export interface RecordSpec {
  note: string;
  model: { path: string; n_ctx: number; flash_attn: boolean };
  /** track: a word to follow through the layers of the selected token (the lie story: " Tokyo" under " Moscow");
   * shade_probe: record the newest probe's reading of every token (the Inspector's polygraph). */
  inspector: { system: string; user: string; max_tokens: number; select: string; pin: string; track?: string; shade_probe?: boolean };
  probe: { run: string; label: string; point: string; preset: string };
  /** Optional: a pack for one story (the lie story) leaves out the compare of BF16 and Q4_K_M. */
  compare?: { run_a: string; run_b: string; label: string; point: string };
  contrast: { context_a: string; context_b: string; text: string; suffix: string };
  /** more: further questions steered in the same sweep (the grid); layers: the steered window; probe: read the
   * run's probe before and after the vector. */
  steer: { run: string; label: string; prompt: string; neutral: string[]; strengths: number[]; more?: string[]; layers?: [number, number]; max_tokens?: number; probe?: boolean; show?: number; mode?: "add" | "clamp" };
  machine: { gpu: string; vram_used_mib: number; demo_pack: string };
}

const log = (s: string) => console.log(`[record] ${s}`);

/** The first generated token whose text, trimmed, is `want`, else the first generated word token. */
function pick(tokens: { t: string; role: string }[], want: string): number {
  const gen = tokens.map((t, i) => [t, i] as const).filter(([t]) => t.role === "assistant");
  const hit = gen.find(([t]) => t.t.trim() === want.trim());
  if (hit) return hit[1];
  const word = gen.find(([t]) => /\w/.test(t.t));
  return word ? word[1] : -1;
}

export async function record(spec: RecordSpec): Promise<Pack> {
  const h = await get<Health>("/api/health");
  if (h.mode !== "live") throw new Error("umbra serve must run in live mode (not --demo) to record");

  log("model " + spec.model.path);
  const m = await loadModel(spec.model.path, { gpu: true, flash: spec.model.flash_attn, n_ctx: spec.model.n_ctx });
  const base = await loadLive(h, null);

  log("doctor");
  const t0 = Date.now();
  const doc = doctorView(await post("/api/model/doctor", {}));
  doc.seconds = +((Date.now() - t0) / 1000).toFixed(1);

  log("inspector");
  const g0 = Date.now();
  const s = spec.inspector;
  const { session, tokens } = await inspect(s.system, s.user, s.max_tokens, 0, () => undefined);
  const nGen = tokens.filter((t) => t.role === "assistant").length;
  const sel = pick(tokens, s.select);
  const pin = pick(tokens, s.pin);
  const ins: Inspector = { system: s.system, user: s.user, max_tokens: s.max_tokens, temperature: 0, tok_per_s: Math.round(nGen / ((Date.now() - g0) / 1000)), tokens, lens: {}, selected: sel, pinned: pin, lens_seconds: 0, lens_device: "server" };
  const l0 = Date.now();
  for (const i of [...new Set([sel, pin])].filter((i) => i >= 0)) {
    const l = await lens(session, i, i === sel && s.track ? [s.track] : []);
    ins.lens[String(i)] = l;
    const kv = l.kv_by_layer[l.kv_by_layer.length - 1];
    if (kv) ins.tokens[i] = { ...ins.tokens[i], k: kv[0], v: kv[1] };
  }
  ins.lens_seconds = +((Date.now() - l0) / 1000 / Math.max(1, Object.keys(ins.lens).length)).toFixed(1);
  if (s.shade_probe) {
    log("probe shading");
    ins.probe_shade = { ...(await probeShade(session)), session: "" };
  }

  log("probe " + spec.probe.run);
  const pr = probeView(await post("/api/runs/" + encodeURIComponent(spec.probe.run) + "/probe", { label: spec.probe.label, point: spec.probe.point, preset: spec.probe.preset }));

  const c = spec.compare;
  if (c) log("compare " + c.run_a + " vs " + c.run_b);
  const cmp = c ? compareView(await post("/api/compare", { run_a: c.run_a, run_b: c.run_b, label: c.label, point: c.point })) : null;

  log("contrast");
  const con = contrastView(await post("/api/contrast", { ...spec.contrast, transplant: true, noise_floor: doc.noise_floor || undefined }));

  log("direction and steer " + spec.steer.run);
  const dir: J = await post("/api/runs/" + encodeURIComponent(spec.steer.run) + "/direction", { label: spec.steer.label });
  const w = spec.steer;
  const st: J = await post("/api/steer", {
    cvec_path: dir.cvec_path,
    prompts: [w.prompt, ...(w.more ?? [])],
    neutral_prompts: w.neutral,
    strengths: w.strengths,
    ...(w.layers ? { layer_start: w.layers[0], layer_end: w.layers[1] } : {}),
    ...(w.max_tokens ? { max_tokens: w.max_tokens } : {}),
    ...(w.probe || w.mode === "clamp" ? { probe: w.run, probe_label: w.label, probe_layer: dir.best_layer } : {}),
    ...(w.mode ? { mode: w.mode } : {}),
  });
  const steering = steeringView(dir, st);
  if (w.show !== undefined && steering.strengths.includes(w.show)) steering.current = w.show;
  if (w.layers) steering.recommended = w.layers;

  const after = await loadLive(h, null);
  const machine: Machine = { ...base.machine, gpu: spec.machine.gpu, vram_used_mib: spec.machine.vram_used_mib || (m?.vram_mib ?? 0), queue: null, runs_dir: "runs/", reports_dir: "runs/<run>/reports", demo_pack: spec.machine.demo_pack };
  const pack: Pack = {
    schema: base.schema,
    provenance: "recorded",
    note: spec.note,
    machine,
    model: m,
    doctor: doc,
    inspector: ins,
    probes: [pr.view],
    probe_extras: pr.extras,
    compare: cmp,
    contrast: con,
    steering,
    runs: after.runs,
    reports: after.reports,
  };
  return redact(pack, [
    [String(h.runs_dir ?? ""), "runs"],
    [String(m?.path ?? "").replace(/[\\/][^\\/]*$/, ""), "models"],
  ]);
}

/** The pack ships with the site: the folders of the machine it was recorded on become runs/ and models/. */
function redact(pack: Pack, pairs: [string, string][]): Pack {
  let s = JSON.stringify(pack);
  for (const [from, to] of pairs) {
    if (!from) continue;
    for (const v of new Set([from, from.replace(/\\/g, "/"), from.replace(/\//g, "\\")])) s = s.split(JSON.stringify(v).slice(1, -1)).join(to);
  }
  return JSON.parse(s) as Pack;
}
