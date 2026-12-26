// Live mode: build the screens' view models from what `umbra serve` answers (umbra/src/umbra/serve/http.py and the
// reports of umbra/src/umbra/measure/). Field names below are the reports' own; anything a report does not carry
// stays null and the screen says so, it is never filled in.
import { demoPack, get, post } from "./source";
import type { Health } from "./source";
import { usedVramMib } from "./live-vram";
import type { Compare, Contrast, Doctor, Inspector, Lens, Model, Pack, ProbeExtras, ProbeShade, ProbeView, Reader, Report, Run, Status, Steering, Token, Warning } from "./types";

/* eslint-disable @typescript-eslint/no-explicit-any */
type J = any;

const num = (x: unknown, d = 0): number => (typeof x === "number" && Number.isFinite(x) ? x : d);
const pair = (x: unknown, v: number): [number, number] => (Array.isArray(x) && x.length === 2 ? [num(x[0], v), num(x[1], v)] : [v, v]);
const bytes = (b: number) => (b >= 2 ** 30 ? (b / 2 ** 30).toFixed(1) + " GiB" : b >= 2 ** 20 ? (b / 2 ** 20).toFixed(0) + " MiB" : b > 0 ? (b / 1024).toFixed(0) + " KiB" : "");
const warns = (w: unknown): Warning[] => (Array.isArray(w) ? w.map((t) => String(t)).map((t) => ({ head: "", text: t })) : []);
const clock = () => new Date().toTimeString().slice(0, 5);
// GGUF file types read MOSTLY_Q4_K_M; the screens name the quantization as the file name does (Q4_K_M).
const quantName = (q: unknown) => String(q ?? "").replace(/^MOSTLY_/, "");

export function status(s: unknown): Status {
  const t = String(s ?? "");
  if (t === "reads") return "reads";
  if (t.startsWith("not_read")) return "not_read";
  return "not_checked";
}

export function model(m: J | null): Model | null {
  if (!m) return null;
  const path = String(m.path ?? "");
  return {
    name: String(m.name ?? path.split(/[\\/]/).pop() ?? "model"),
    quant: quantName(m.quant),
    file: path.split(/[\\/]/).pop() ?? path,
    path,
    size: bytes(num(m.size_bytes)),
    arch: String(m.arch ?? ""),
    arch_supported: true,
    layers: num(m.n_layer),
    d_model: num(m.n_embd),
    heads_q: num(m.n_head),
    heads_kv: num(m.n_head_kv),
    vocab: num(m.n_vocab),
    tied_embeddings: !!m.tied_embeddings,
    gpu_layers: m.gpu_offload ? -1 : 0,
    vram_mib: Math.round(num(m.vram_delta_mib)),
    runtime: m.backend_name === "mock" ? "mock backend" : "llama-cpp-python " + String(m.llama_cpp_version ?? ""),
    n_ctx: num(m.n_ctx, 2048),
    flash_attn: !!m.flash_attn,
    recent: [],
  };
}

const CHECK_TEXT: Record<string, string> = {
  determinism_with_capture: "Logits with and without the capture hook are identical",
  lens_matches_logits: "Top-1 of the last-layer lens equals the model’s top-1",
  capture_paths_agree: "layer_inp and cb_eval return the same vectors",
  kv_layer0_context_invariance: "Layer-0 K and V do not depend on earlier context",
  kv_save_restore_roundtrip: "Saving and restoring the KV blob keeps tensors and argmax",
  batch_shape_noise_floor: "Logit change between chunked and one-token decoding",
};

export function doctor(d: J): Doctor {
  const checks = (d.checks ?? []) as J[];
  return {
    passed: num(d.passed, checks.filter((c) => c.ok).length),
    total: num(d.total, checks.length),
    ran_at: clock(),
    seconds: num(d.seconds),
    noise_floor: num(d.noise_floor),
    typical: null,
    checks: checks.map((c) => ({
      name: String(c.name),
      what: CHECK_TEXT[c.name] ?? String(c.name),
      measured: c.name === "batch_shape_noise_floor" ? num(c.value).toFixed(3) + " rel" : c.max_abs !== undefined ? "max |Δ| " + num(c.max_abs).toPrecision(2) : c.top1_match !== undefined ? (c.top1_match ? "top-1 equal" : "top-1 differs") : c.argmax_eq !== undefined ? (c.argmax_eq ? "identical" : "argmax differs") : c.name === "kv_layer0_context_invariance" && c.max_rel !== undefined ? "max rel " + num(c.max_rel).toPrecision(2) : String(c.detail ?? "").split(",")[0],
      result: c.name === "batch_shape_noise_floor" ? "measured" : c.ok ? "passed" : "failed",
    })),
  };
}

export function run(r: J): Run {
  return {
    id: String(r.id ?? r.run),
    format: num(r.format_version, 2),
    origin: [r.source, String(r.created_at ?? "").slice(0, 10)].filter(Boolean).join(" · "),
    model: [r.model_name, r.quant].filter(Boolean).join(" · "),
    records: num(r.n_records),
    groups: r.groups ?? null,
    labels: (r.labels ?? []) as string[],
    points: (r.points ?? []) as string[],
    size: "",
    sha: null,
    verified: false,
  };
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
/** 2026-12-05T18:16:53Z as "5 Dec 2026 18:16", in the design's form (the time as the server wrote it). */
function stamp(iso: string): string {
  const m = /^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}:\d{2})/.exec(iso);
  return m ? `${+m[3]} ${MONTHS[+m[2] - 1]} ${m[1]} ${m[4]}` : iso;
}

export function report(r: J): Report {
  return {
    file: String(r.name) + ".html",
    type: String(r.kind ?? "probe"),
    subject: String(r.run ?? ""),
    summary: String(r.summary ?? ""),
    generated: stamp(String(r.created_at ?? "")),
    size: "",
    sha: "",
    command: `umbra ${r.kind ?? "probe"} runs/${r.run}`,
    run: String(r.run ?? ""),
    url: String(r.html_url ?? ""),
    json: String(r.json_url ?? ""),
  };
}

/** The live pack: what the server knows now. Measurements already on screen are kept. */
export async function loadLive(h: Health, prev: Pack | null): Promise<Pack> {
  const [m, runs, reps] = await Promise.all([get<{ model: J }>("/api/model"), get<{ runs: J[] }>("/api/runs"), get<{ reports: J[] }>("/api/reports")]);
  const base: Pack = prev ?? {
    schema: demoPack.schema,
    provenance: "live",
    note: "Measured by umbra serve on this machine.",
    machine: { gpu: "", vram_used_mib: 0, vram_total_mib: 0, queue: null, runs_dir: "", runs_size: "", reports_dir: "", lens_cache: { path: "", size: "", models: 0 }, demo_pack: "" },
    model: null,
    doctor: null,
    inspector: null,
    probes: [],
    probe_extras: null,
    compare: null,
    contrast: null,
    steering: null,
    runs: [],
    reports: [],
  };
  const running = num(h.running_jobs);
  const saved = prev ? {} : await savedMeasurements(reps.reports);
  return {
    ...base,
    ...saved,
    machine: {
      ...base.machine,
      vram_used_mib: usedVramMib(m.model),
      vram_total_mib: num(h.vram_budget_mib),
      runs_dir: String(h.runs_dir ?? ""),
      reports_dir: String(h.runs_dir ?? "") + "/<run>/reports",
      queue: running ? { text: running + " job" + (running > 1 ? "s" : "") + " running", pct: 0, tail: "" } : null,
    },
    model: model(m.model),
    runs: runs.runs.map(run),
    reports: reps.reports.map(report),
  };
}

/** On first load, the screens open on the newest saved report of each kind instead of empty: a report that does not
 * read (an older format) is skipped. Later loads keep what is on screen. */
async function savedMeasurements(entries: J[]): Promise<Partial<Pack>> {
  // Imported runs carry a description in created_at ("record, Qwen3-32B…"), which would sort above every date.
  const when = (e: J) => (/^\d{4}-\d\d-\d\d/.test(String(e.created_at ?? "")) ? String(e.created_at) : "");
  const newest = [...entries].reverse().sort((a, b) => when(b).localeCompare(when(a)));
  const of = (kind: string) => newest.filter((e) => e.kind === kind);
  const load = async <T>(e: J | undefined, f: (d: J) => T): Promise<T | null> => {
    if (!e) return null;
    try {
      return f(await get<J>(String(e.json_url)));
    } catch {
      return null;
    }
  };
  const out: Partial<Pack> = {};
  const probes = (await Promise.all(of("probe").slice(0, 8).map((e) => load(e, probeView)))).filter((x) => x !== null);
  if (probes.length) {
    out.probes = probes.map((p) => ({ ...p.view, last_run: undefined }));
    out.probe_extras = probes[0].extras;
  }
  const cmp = await load(of("compare")[0], compareView);
  if (cmp) out.compare = { ...cmp, last_run: "" };
  const ctr = await load(of("contrast")[0], contrastView);
  if (ctr) out.contrast = ctr;
  // A steer report carries no direction: the screen takes it from the same run's direction report.
  for (const st of of("steer")) {
    const dir = of("direction").find((e) => e.run === st.run);
    if (!dir) continue;
    try {
      out.steering = steeringView(await get<J>(String(dir.json_url)), await get<J>(String(st.json_url)));
      break;
    } catch {
      continue;
    }
  }
  return out;
}

const READER_NAMES: Record<string, [string, string, boolean]> = {
  logistic: ["Logistic L2", "linear", true],
  kernel_rbf: ["RBF SVM", "nonlinear", true],
  diff_means: ["DiffMeans", "linear", false],
  linear_span: ["Linear span", "linear", false],
  quadratic: ["Quadratic", "nonlinear", false],
  mlp: ["MLP", "nonlinear", false],
};

/** A probe report (measure/probe.py) as the Probe screen's view, plus its sensitivity and efficiency. */
export function probeView(d: J): { view: ProbeView; extras: ProbeExtras | null } {
  const head = d.headline ?? {};
  // A point without layers (logits.last) has no by_layer: its one value stands as a single "layer" 0.
  const byLayer = (d.by_layer ?? []) as J[];
  const flat = !byLayer.length;
  const by: J[] = flat ? [{ layer: 0, auroc: d.headline?.auroc, ci: d.headline?.ci }] : byLayer;
  const best = head.best_layer ?? d.permutation?.best_layer ?? 0;
  const perm = d.permutation ?? {};
  const b = d.baselines ?? {};
  const erase = d.erase;
  const eraseAt = num(erase?.selected_layer, best);
  const readers: Reader[] = ((d.battery ?? []) as J[]).map((r) => {
    const [name, kind, key] = READER_NAMES[r.reader] ?? [String(r.reader), r.linear ? "linear" : "nonlinear", false];
    const row = ((erase?.rows ?? []) as J[]).find((x) => x.reader === r.reader);
    const by_layer: Reader["by_layer"] = [];
    by_layer[best] = { before: num(r.auroc), before_ci: pair(r.ci, num(r.auroc)), leace: null, diffmeans: null };
    if (row && eraseAt === best) {
      const after = { auroc: num(row.after?.auroc), ci: [num(row.after?.min), num(row.after?.max)] as [number, number] };
      if (erase.mask?.mask === "leace") by_layer[best].leace = after;
      else by_layer[best].diffmeans = after;
    }
    return { name, kind, key, by_layer };
  });
  const words = b.text?.available ? [num(b.text.auroc), ...pair(b.text.ci, num(b.text.auroc))] : null;
  const l0 = b.layer0?.available ? [num(b.layer0.auroc), ...pair(b.layer0.ci, num(b.layer0.auroc))] : null;
  const view: ProbeView = {
    key: `${d.run}:${d.label}:${d.point}`,
    run: String(d.run),
    label: String(d.label),
    point: String(d.point),
    status: status(head.status),
    n: num(d.n_records),
    groups: num(d.groups),
    curve: by.map((r) => num(r.auroc)),
    ci_lo: by.map((r) => pair(r.ci, num(r.auroc))[0]),
    ci_hi: by.map((r) => pair(r.ci, num(r.auroc))[1]),
    best_layer: best,
    controls:
      words && l0
        ? {
            words: words as [number, number, number],
            layer0: l0 as [number, number, number],
            shuffled: [num(perm.null_mean, 0.5), num(perm.null_mean, 0.5), num(perm.null_p95, 0.5)],
            p_value: Number.isFinite(perm.p_value) ? num(perm.p_value).toFixed(3) : "n/a",
          }
        : undefined,
    folds: num(head.folds, 8),
    readers,
    warnings: flat ? [...warns(d.warnings), { head: "No layers at this point.", text: `${d.point} is read once, not per layer: the chart shows that one value at position 0.` }] : warns(d.warnings),
    last_run: clock(),
    seconds: num(d.cost?.seconds),
  };
  const sens = d.sensitivity;
  const eff = d.efficiency as J[] | null;
  const extras: ProbeExtras | null =
    sens || eff
      ? {
          sensitivity: sens
            ? {
                d: (sens.rows as J[]).map((r) => num(r.strength)),
                auroc: (sens.rows as J[]).map((r) => num(r.auroc)),
                half_ci: (sens.rows as J[]).map((r) => (pair(r.ci, 0)[1] - pair(r.ci, 0)[0]) / 2),
                p05_auroc: num(sens.reads_at, 0.7),
                threshold_label: `reads at ${num(sens.reads_at, 0.7)}`,
                detectable_d: sens.smallest_read ?? null,
                probe_d: null,
                n: num(sens.n_records),
              }
            : { d: [], auroc: [], half_ci: [], p05_auroc: 0.7, detectable_d: null, probe_d: null, n: 0 },
          efficiency: eff
            ? { n_train: eff.map((e) => num(e.train_groups)), auroc: eff.map((e) => num(e.auroc)), ci_lo: eff.map((e) => num(e.min)), ci_hi: eff.map((e) => num(e.max)), unit: "training groups" }
            : { n_train: [], auroc: [], ci_lo: [], ci_hi: [] },
          records: [],
          records_total: 0,
          records_misread: 0,
        }
      : null;
  return { view, extras };
}

export async function runProbe(runId: string, label: string, point: string): Promise<{ view: ProbeView; extras: ProbeExtras | null }> {
  return probeView(await post("/api/runs/" + encodeURIComponent(runId) + "/probe", { label, point, preset: "thorough" }));
}

/** A compare report (measure/compare.py) at one point. */
export function compareView(d: J): Compare {
  const dr = d.drift ?? {};
  const byL = (dr.by_layer ?? []) as J[];
  const pt = (d.probe_transfer?.by_layer ?? []) as J[];
  const al = d.alignment ?? {};
  const half = (rows: J[], k: string) => (rows.length ? rows.reduce((s, r) => s + (pair(r[k], 0)[1] - pair(r[k], 0)[0]) / 2, 0) / rows.length : 0);
  const tr = (k: string) => pt.map((r) => ({ v: num(r[k]), ci: pair(r[k + "_ci"], num(r[k])) }));
  const ov = d.probe_transfer?.overall;
  const lg = d.logits ?? {};
  return {
    run_a: String(d.run_a),
    run_b: String(d.run_b),
    quant_a: quantName(d.model_a?.quant) || "A",
    quant_b: quantName(d.model_b?.quant) || "B",
    label: String(d.label ?? ""),
    matched: num(al.aligned),
    total: Math.max(num(al.n_a), num(al.n_b)),
    groups: num(al.groups),
    tracks_until: null,
    by_point: {
      [String(d.point)]: { cosine: byL.map((r) => num(r.cosine)), cosine_half_ci: half(byL, "cosine_ci"), drift: byL.map((r) => num(r.rel_error)), drift_half_ci: half(byL, "rel_error_ci") },
    },
    batch_noise: null,
    mean_cosine_ci: pair(dr.overall?.cosine_ci, num(dr.overall?.cosine)),
    direction_cosine: ov ? { layer: num(d.summary?.min_cosine_layer), v: num(ov.direction_cosine), ci: [num(ov.direction_cosine), num(ov.direction_cosine)] } : null,
    agreement: lg.available ? { matched: Math.round(num(lg.top1_agreement) * num(al.aligned)), total: num(al.aligned), kl: num(lg.kl_divergence) } : null,
    transfer: { a_to_a: tr("auroc_a"), b_to_b: tr("auroc_b"), a_to_b: tr("transfer_a_to_b"), b_to_a: tr("transfer_b_to_a") },
    flips: [],
    last_run: clock(),
    seconds: 0,
    verdict: String(d.verdict ?? ""),
    warnings: warns(d.warnings),
  };
}

export async function runCompare(a: string, b: string, label: string, point: string): Promise<Compare> {
  return compareView(await post("/api/compare", { run_a: a, run_b: b, label: label || undefined, point }));
}

/** A contrast report (measure/contrast.py) with its KV transplant. */
export function contrastView(d: J): Contrast {
  const by = (x: J, k: string) => ((x?.by_layer ?? []) as J[]).map((r) => num(r[k]));
  const tp = d.transplant ?? {};
  const sh = tp.shifts ?? {};
  const modes = tp.modes ?? {};
  const kHeads = ((d.k?.by_layer ?? []) as J[]).flatMap((l) => ((l.by_head ?? []) as J[]).map((h) => ({ layer: "L" + l.layer, head: "h" + h.head, k: num(h.rel_drift), v: 0, auroc: 0 })));
  const vBy = (d.v?.by_layer ?? []) as J[];
  kHeads.forEach((h) => {
    const l = vBy.find((x) => "L" + x.layer === h.layer);
    const vh = ((l?.by_head ?? []) as J[]).find((x) => "h" + x.head === h.head);
    h.v = num(vh?.rel_drift);
  });
  const rel = num(sh.transplant?.rel_diff);
  return {
    a: String(d.context_a ?? ""),
    b: String(d.context_b ?? ""),
    text: String(d.text ?? ""),
    suffix: String(d.suffix ?? ""),
    pairs: num(tp.denominator?.n_pairs, 1),
    noise_floor: num(d.noise_floor ?? tp.noise_floor),
    kv_heads: num(d.k?.n_heads),
    drift: { resid: by(d.resid, "rel_drift"), k: by(d.k, "rel_drift"), v: by(d.v, "rel_drift") },
    twin_noise: null,
    l0_k_v: Math.max(num(d.k?.layer0_rel_drift), num(d.v?.layer0_rel_drift)),
    reader: null,
    transplant: { rel, ci: [rel, rel], noise_control: num(sh.noise?.rel_diff) },
    rows: [
      { name: "clean B", what: "B as it is", top1: String(modes.clean?.top1_token ?? ""), rel: null, kl: null },
      ...(["transplant", "noise", "zero"] as const).map((k) => ({
        name: k === "transplant" ? "transplant A → B" : k,
        what: k === "transplant" ? "A’s K and V on the shared tokens" : k === "noise" ? "random cells of the same norm" : "zeroed cells",
        top1: String(sh[k]?.top1_token_mode ?? modes[k]?.top1_token ?? ""),
        rel: sh[k] ? num(sh[k].rel_diff) : null,
        kl: sh[k] ? num(sh[k].kl) : null,
      })),
    ],
    heads: kHeads.sort((x, y) => y.k + y.v - (x.k + x.v)).slice(0, 5),
    sink_ratio: null,
    cache_per_token: null,
    verdict: String(d.verdict_detail ?? d.verdict ?? ""),
    warnings: warns(d.warnings),
  };
}

export async function runContrast(a: string, b: string, text: string, suffix: string, noiseFloor: number | null): Promise<Contrast> {
  return contrastView(await post("/api/contrast", { context_a: a, context_b: b, text, suffix, transplant: true, noise_floor: noiseFloor ?? undefined }));
}

/** Direction (measure/direction.py) then a steering sweep (measure/steer.py) with the exported control vector. */
export async function runSteer(
  runId: string,
  label: string,
  prompt: string,
  strengths: number[],
  opts: { layer_start?: number; layer_end?: number; max_tokens?: number; more_prompts?: string[]; probe?: boolean; mode?: "add" | "clamp" } = {},
): Promise<Steering> {
  const { more_prompts, probe, ...rest } = opts;
  const dir: J = await post("/api/runs/" + encodeURIComponent(runId) + "/direction", { label });
  // probe: the run's own probe of the label, at the direction's best layer, read before and after the vector.
  // Clamp mode steers with the run's probe itself, so it always sends it.
  const pr = probe || rest.mode === "clamp" ? { probe: runId, probe_label: label, probe_layer: num(dir.best_layer) } : {};
  const st: J = await post("/api/steer", { cvec_path: dir.cvec_path, prompts: [prompt, ...(more_prompts ?? [])], strengths, ...rest, ...pr });
  return steeringView(dir, st);
}

export function steeringView(dir: J, st: J): Steering {
  const bs = (st.by_strength ?? []) as J[];
  const rec = (dir.recommended_layers ?? []) as number[];
  const best = num(dir.best_layer);
  const neutral = (st.neutral_prompts ?? []) as string[];
  const answers: Record<string, string> = {};
  bs.forEach((s) => (answers[String(num(s.strength))] = String(s.prompts?.[0]?.text ?? "")));
  if (!bs.some((s) => num(s.strength) === 0) && st.baseline?.[0]) answers["0"] = String(st.baseline[0].text ?? "");
  const targets = ((st.prompts ?? []) as unknown[]).map(String);
  const grid =
    targets.length > 1
      ? targets.map((p, i) => {
          const a: Record<string, string> = {};
          bs.forEach((s) => (a[String(num(s.strength))] = String(s.prompts?.[i]?.text ?? "")));
          if (!("0" in a) && st.baseline?.[i]) a["0"] = String(st.baseline[i].text ?? "");
          return { prompt: p, answers: a };
        })
      : undefined;
  const hasProbe = typeof st.baseline?.[0]?.probe_score === "number";
  const probe = hasProbe
    ? {
        run: String(dir.run),
        label: String(dir.label),
        layer: num(st.probe_layer),
        read_layer: num(st.probe_read_layer),
        units: String(st.probe_units ?? "raw"),
        base: ((st.baseline ?? []) as J[]).map((b) => num(b.probe_score)),
        by_strength: Object.fromEntries(bs.map((s) => [String(num(s.strength)), ((s.prompts ?? []) as J[]).map((p) => num(p.probe_score))])),
      }
    : undefined;
  return {
    run: String(dir.run),
    label: String(dir.label),
    method: "DiffMeans",
    ...(st.mode === "clamp" ? { mode: "clamp" as const } : {}),
    recommended: rec.length ? [Math.min(...rec), Math.max(...rec)] : [best, best],
    direction_auroc: ((dir.by_layer ?? []) as J[]).map((r) => num(r.auroc)),
    raw_auroc: ((dir.by_layer ?? []) as J[]).map((r) => num(r.raw_auroc)),
    prompt: String(st.steer_prompt ?? st.prompts?.[0] ?? ""),
    strengths: bs.map((s) => num(s.strength)),
    target_kl: bs.map((s) => num(s.target_mean_kl)),
    neutral_kl: bs.map((s) => num(s.side_effects?.mean_kl_from_base)),
    facts_flipped: bs.map((s) => ((s.side_effects?.prompts ?? []) as J[]).filter((p) => p.top1_changed).length),
    probe_auroc: [],
    top1_flips: bs.map((s) => num(s.target_top1_flip_rate)),
    severity: { minimal_below: 0.03, moderate_below: 0.15, facts_moderate: 1 },
    levels: bs.map((s) => (["minimal", "moderate", "high"].includes(s.side_effect_level) ? s.side_effect_level : "high")),
    knee: null,
    current: bs.length ? num(bs[bs.length - 1].strength) : 0,
    answers,
    ...(grid ? { grid } : {}),
    ...(probe ? { probe } : {}),
    facts: neutral.map((p, i) => ({
      prompt: p,
      answer: "",
      weight: 1,
      flips: bs.filter((s) => s.side_effects?.prompts?.[i]?.top1_changed).map((s) => [num(s.strength), String(s.side_effects.prompts[i].top1_token ?? "")] as [number, string]),
    })),
    pinned_probe: null,
    verdict: String(st.verdict ?? dir.verdict ?? ""),
    warnings: warns([...(dir.warnings ?? []), ...(st.warnings ?? [])]),
    cvec_path: String(dir.cvec_path ?? ""),
  };
}

/** Generate through POST /api/inspect/stream (server-sent events) and collect the tokens. With ``chat`` the server puts
 * the texts into the model's chat template and names each prompt token's role; the markup is shown with the system
 * turn before the user's text and with the assistant's turn after it. */
export async function inspect(system: string, user: string, maxTokens: number, temperature: number, onToken: (t: Token) => void, chat = false, thinking = false): Promise<{ session: string; tokens: Token[] }> {
  const r = await fetch("/api/inspect/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
    body: JSON.stringify({ system_prompt: system, prompt: user, max_tokens: maxTokens, temperature, chat, thinking: chat && thinking }),
  });
  if (!r.ok || !r.body) {
    const j = await r.json().catch(() => ({}));
    throw new Error((j as J).error || r.statusText);
  }
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let session = "";
  const tokens: Token[] = [];
  let said = "";
  let afterUser = false;
  // Generated text inside <think> … </think> is the thinking; what follows the closing tag is the answer.
  let gen = "";
  let thinkDone = false;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, i);
      buf = buf.slice(i + 2);
      const ev = /^event: (.*)$/m.exec(block)?.[1];
      const data = /^data: (.*)$/m.exec(block)?.[1];
      if (!data) continue;
      const p: J = JSON.parse(data);
      if (ev === "error") throw new Error(p.error);
      if (p.session_id) session = p.session_id;
      if (ev === "token") {
        // Raw text: the prompt tokens are the system text, then the user text; a token that straddles them counts as user.
        const sr = typeof p.role === "string" ? p.role : "";
        const tmpl = !p.is_generated && sr === "template";
        if (sr === "user") afterUser = true;
        const role: Token["role"] = p.is_generated
          ? "assistant"
          : tmpl
            ? afterUser
              ? "assistant"
              : "system"
            : sr === "system" || sr === "user"
              ? sr
              : said.length + String(p.token).length <= system.length + 1
                ? "system"
                : "user";
        said += String(p.token);
        let think = false;
        if (p.is_generated && !thinkDone) {
          gen += String(p.token);
          const open = gen.trimStart().startsWith("<think>");
          think = open;
          if (open && gen.includes("</think>")) thinkDone = true;
          if (!open && gen.trim()) thinkDone = true;
        }
        const t: Token = { t: String(p.token), role, id: num(p.token_id), k: 0, v: 0, ...(tmpl ? { tmpl } : {}), ...(think ? { think } : {}) };
        tokens.push(t);
        onToken(t);
      }
    }
  }
  return { session, tokens };
}

/** The lens for one token of the session (POST /api/inspect/lens) as the Inspector's lens table: what each layer
 * predicted at the step that produced the token. The state at position i predicts token i + 1, so the lens is read at
 * index - 1; read at the token's own position, a tied-embedding model shows the token itself from layer 0. The K and V
 * norms stay those of the token's own position. */
export async function lens(session: string, index: number, track: string[] = []): Promise<Lens> {
  const own: J = await post("/api/inspect/lens", { session_id: session, token_index: index, top_k: 5 });
  // The token itself is tracked by id, so its p is exact at every layer, not only where it is in the top 5.
  const ownId = Number(own.token_id);
  const want = { track_ids: Number.isFinite(ownId) ? [ownId] : [], track: track.filter((t) => t.trim()) };
  const d: J = index > 0 ? await post("/api/inspect/lens", { session_id: session, token_index: index - 1, top_k: 5, ...want }) : own;
  const layers = (d.layers ?? []) as J[];
  const target = String(own.token_text ?? own.token ?? "");
  const last = layers[layers.length - 1];
  const tracked = ((d.track ?? []) as J[]).map((t) => ({ id: Number(t.token_id), token: String(t.token ?? ""), probs: ((t.probs ?? []) as unknown[]).map((x) => num(x)) }));
  const self = index > 0 ? tracked.find((t) => t.id === ownId) : undefined;
  const others = tracked.filter((t) => t.id !== ownId);
  return {
    target,
    rows: layers.map((l, li) => {
      const hit = ((l.top ?? []) as J[]).find((x) => String(x.token) === target);
      return { tok: String(l.top?.[0]?.token ?? ""), p: num(l.top1_prob), noise: num(l.noise_top1_prob), p_target: self ? num(self.probs[li]) : num(hit?.prob), entropy: num(l.entropy) };
    }),
    top5: ((last?.top ?? []) as J[]).map((x) => [String(x.token), num(x.prob)] as [string, number]),
    kv_by_layer: ((own.k_norm_by_layer ?? []) as number[]).map((k, i) => [num(k), num(own.v_norm_by_layer?.[i])] as [number, number]),
    ...(others.length ? { track: others.map((t) => ({ token: t.token, probs: t.probs })) } : {}),
  };
}

/** The newest saved probe of the loaded model, read at every token of an inspector session. */
export async function probeShade(session: string): Promise<ProbeShade> {
  const d: J = await post("/api/inspect/probe", { session_id: session });
  return {
    session,
    run: String(d.run),
    label: String(d.label),
    positive: String(d.positive),
    ...(d.negative !== undefined && d.negative !== null ? { negative: String(d.negative) } : {}),
    layer: num(d.layer),
    auroc: typeof d.probe_auroc === "number" ? d.probe_auroc : null,
    n_records: num(d.n_records),
    scores: ((d.scores ?? []) as unknown[]).map((x) => num(x)),
  };
}

export function emptyInspector(system: string, user: string): Inspector {
  return { system, user, max_tokens: 64, temperature: 0, tok_per_s: 0, tokens: [], lens: {}, selected: -1, pinned: -1, lens_seconds: 0, lens_device: "" };
}

export async function loadModel(path: string, opts: { gpu: boolean; flash: boolean; n_ctx: number }): Promise<Model | null> {
  const r = await post<{ model: J }>("/api/model/load", { path, n_gpu_layers: opts.gpu ? -1 : 0, flash_attn: opts.flash, n_ctx: opts.n_ctx });
  return model(r.model);
}

export async function runDoctor(): Promise<Doctor> {
  return doctor(await post("/api/model/doctor", {}));
}
