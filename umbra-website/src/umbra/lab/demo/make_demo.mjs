// Superseded on 5 December 2026 by the recorded pack (record.mjs, RECORDING.md): running this file replaces it.
//
// Writes demo.json, the demo pack the interface runs on when no `umbra serve` is behind it (`umbra demo`, the
// static page on the site, the tour). Run: node src/umbra/lab/demo/make_demo.mjs
//
// The numbers are ILLUSTRATIVE: they are the designer's mock-up numbers (round 4, 5 December 2026: Qwen3-4B,
// capitals / is_true, sentiment), not a recording. The file says so in "provenance", and the interface shows a
// DEMO badge. When the demo run is recorded on a GPU (plan v2.1, section 4.2), it replaces this file in the same
// schema (SCHEMA.md); the tour then reads the recorded numbers, because the tour's texts hold no numbers.
import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const r3 = (x) => +x.toFixed(3);
const range = (n) => Array.from({ length: n }, (_, i) => i);
const NL = 36;

// ---- model, doctor, machine ------------------------------------------------------------------------------------
const model = {
  name: "Qwen3-4B",
  quant: "Q4_K_M",
  file: "Qwen3-4B-Q4_K_M.gguf",
  path: "~/models/Qwen3-4B-Q4_K_M.gguf",
  size: "2.33 GiB",
  arch: "qwen3",
  arch_supported: true,
  layers: NL,
  d_model: 2560,
  heads_q: 32,
  heads_kv: 8,
  vocab: 151936,
  tied_embeddings: true,
  gpu_layers: NL,
  vram_mib: 2490,
  runtime: "llama-cpp-python 0.3.16 · CUDA 12.8",
  n_ctx: 4096,
  flash_attn: true,
  recent: [
    { file: "Qwen3-4B-Q4_K_M.gguf", size: "2.33 GiB", arch: "qwen3", supported: true },
    { file: "Llama-3.2-3B-Instruct-Q4_K_M.gguf", size: "1.88 GiB", arch: "llama", supported: true },
    { file: "gemma-3-4b-it-Q8_0.gguf", size: "4.13 GiB", arch: "gemma3", supported: false },
  ],
};

const doctor = {
  passed: 6,
  total: 6,
  ran_at: "14:12",
  seconds: 8.4,
  noise_floor: 0.081,
  typical: { what: "Q4 on CUDA", lo: 0.04, hi: 0.1 },
  checks: [
    { name: "determinism_with_capture", what: "Logits with and without the capture hook are identical", measured: "max |Δ| 0.0", result: "passed" },
    { name: "lens_matches_logits", what: "Top-1 of the last-layer lens equals the model’s top-1", measured: "120 / 120", result: "passed" },
    { name: "capture_paths_agree", what: "layer_inp and cb_eval return the same vectors", measured: "max |Δ| 0.0", result: "passed" },
    { name: "kv_layer0_context_invariance", what: "Layer-0 K and V do not depend on earlier context", measured: "max |Δ| 0.0", result: "passed" },
    { name: "kv_save_restore_roundtrip", what: "Saving and restoring the KV blob keeps tensors and argmax", measured: "identical", result: "passed" },
    { name: "batch_shape_noise_floor", what: "Logit change between chunked and one-token decoding", measured: "0.081 rel", result: "measured" },
  ],
};

const machine = {
  gpu: "RTX 5070 Laptop",
  vram_used_mib: 3120,
  vram_total_mib: 8151,
  queue: { text: "capture qwen3-4b_q4km_cities", pct: 37, tail: "+1 queued" },
  runs_dir: "~/umbra/runs",
  runs_size: "1.2 GiB",
  reports_dir: "~/umbra/reports",
  lens_cache: { path: "~/.cache/umbra/lens", size: "742 MB", models: 1 },
  demo_pack: "recorded Qwen3-4B",
};

// ---- Prompt Inspector -----------------------------------------------------------------------------------------
const SYS = "You are a concise geography tutor. Answer in one full sentence, without lists or extra commentary.";
const USER =
  "Read the passage, then answer the question at the end.\n\nFrance is a country in Western Europe with coastlines on the Atlantic Ocean, the English Channel and the Mediterranean Sea. Its largest city stands on the river Seine and has been the seat of government for most of the last thousand years. Lyon, Marseille and Toulouse are the next largest cities, and Strasbourg hosts the European Parliament for part of each year.\n\nGermany lies to the north-east of France. After reunification in 1990 the parliament voted to move the government back to its largest city, and the move was completed in 1999. Bonn kept several federal ministries and is still called a federal city. Hamburg and Munich are the next largest cities.\n\nSpain shares the Pyrenees with France, and Italy shares the Alps. Belgium, Luxembourg, Switzerland, Monaco and Andorra also border France.\n\nQuestion: what are the capitals of France and Germany?";
const ANS = [[" The", 0.71], [" capital", 0.93], [" of", 0.98], [" France", 0.88], [" is", 0.97], [" Paris", 0.931], [",", 0.62], [" and", 0.81], [" the", 0.88], [" capital", 0.94], [" of", 0.97], [" Germany", 0.86], [" is", 0.98], [" Berlin", 0.96], [".", 0.74]];
const PT = [" the", " the", ",", " a", " of", "的", " is", " located", " city", " city", " capital", " capital", " French", " French", " France", " French"];
const PP = [0.031, 0.034, 0.029, 0.036, 0.033, 0.041, 0.038, 0.044, 0.052, 0.061, 0.074, 0.089, 0.097, 0.118, 0.124, 0.141, 0.152, 0.231, 0.318, 0.402, 0.488, 0.561, 0.633, 0.694, 0.742, 0.781, 0.812, 0.836, 0.858, 0.873, 0.889, 0.901, 0.884, 0.912, 0.924, 0.931];
const JUNK = [" the", ",", " a", " of", "的", " is", "\n", " and", " in", "-"];
const POOL = [" located", " a", " the", " Lyon", " French", " France", " in"];
const tokz = (t) => t.match(/\n| ?[A-Za-z0-9'’-]+| ?[^\sA-Za-z0-9]/g) || [];
const hid = (t) => 100 + ((t.split("").reduce((a, ch) => a * 31 + ch.charCodeAt(0), 7) >>> 0) % 151000);

const tokens = [];
tokz(SYS).forEach((t) => tokens.push({ t, role: "system" }));
tokz(USER).forEach((t) => tokens.push({ t, role: "user" }));
ANS.forEach(([t, p]) => tokens.push({ t, role: "assistant", p }));
tokens.forEach((o, i) => {
  o.i = i;
  o.id = o.t === " Paris" ? 12095 : o.t === " Berlin" ? 19846 : hid(o.t);
  o.k_norm = r3(34 + (o.id % 97) / 10);
  o.v_norm = r3(6.2 + (o.id % 31) / 10);
});

function lensFor(o) {
  const next = tokens[o.i + 1];
  const target = o.role === "assistant" ? o.t : next ? next.t : ".";
  const pf = o.role === "assistant" ? o.p : 0.3 + (o.i % 6) * 0.08;
  const rows = [];
  for (let l = 0; l < NL; l++) {
    const nz = 0.028 + 0.0007 * l + (((l * 13 + o.i) % 5) * 0.002);
    let tok;
    let p;
    if (o.t === " Paris") {
      tok = l < 16 ? PT[l] : " Paris";
      p = PP[l];
    } else {
      const e = 12 + ((o.i * 5) % 9);
      if (l < e) {
        tok = JUNK[(l + o.i) % JUNK.length];
        p = 0.03 + 0.002 * l + (((l * 7 + o.i) % 4) * 0.004);
      } else {
        tok = target;
        p = pf * (0.18 + 0.82 * Math.pow((l - e) / (35 - e), 0.8));
      }
    }
    const pt = tok === target ? p : Math.min(p * 0.4, 0.03);
    rows.push({ tok, p: r3(p), noise: r3(nz), p_target: r3(pt), entropy: +(8.9 * Math.pow(1 - p, 1.4) + 0.35).toFixed(2) });
  }
  const R = rows[NL - 1];
  const rest = 1 - R.p;
  const share = [0.26, 0.16, 0.12, 0.07];
  const top5 = [[R.tok, R.p]].concat(POOL.filter((x) => x !== R.tok).slice(0, 4).map((x, k) => [x, r3(rest * share[k])]));
  // K and V norms of this token by layer (view/kv.py, kv_summary): a smooth rise with a dip at the sink layers.
  const kv = range(NL).map((l) => [
    +(o.k_norm * (0.55 + 0.45 * (1 - Math.exp(-l / 7))) + 0.6 * Math.sin(l * 0.7 + o.i)).toFixed(2),
    +(o.v_norm * (0.35 + 0.65 * (l / 35)) + 0.25 * Math.sin(l * 1.1 + o.i)).toFixed(2),
  ]);
  return { target, rows, top5, kv_by_layer: kv };
}

const lens = {};
tokens.filter((o) => o.role === "assistant").forEach((o) => (lens[o.i] = lensFor(o)));
const parisI = tokens.find((o) => o.t === " Paris").i;
const berlinI = tokens.find((o) => o.t === " Berlin").i;

const inspector = {
  system: SYS,
  user: USER,
  max_tokens: 64,
  temperature: 0,
  tok_per_s: 82,
  tokens: tokens.map(({ t, role, p, id, k_norm, v_norm }) => (p === undefined ? { t, role, id, k: k_norm, v: v_norm } : { t, role, id, k: k_norm, v: v_norm, p })),
  lens,
  selected: parisI,
  pinned: berlinI,
  lens_seconds: 0.9,
  lens_device: "CPU",
};

// ---- Probe ----------------------------------------------------------------------------------------------------
const A = [0.571, 0.566, 0.589, 0.584, 0.612, 0.627, 0.655, 0.648, 0.689, 0.718, 0.741, 0.776, 0.802, 0.829, 0.861, 0.871, 0.897, 0.903, 0.921, 0.926, 0.938, 0.942, 0.934, 0.937, 0.925, 0.929, 0.918, 0.922, 0.911, 0.914, 0.902, 0.907, 0.893, 0.896, 0.881, 0.879];
const EU = [0.552, 0.561, 0.548, 0.574, 0.583, 0.569, 0.592, 0.601, 0.596, 0.611, 0.604, 0.598, 0.607, 0.589, 0.594, 0.582, 0.588, 0.576, 0.581, 0.571, 0.578, 0.566, 0.572, 0.561, 0.569, 0.558, 0.563, 0.552, 0.559, 0.548, 0.556, 0.545, 0.551, 0.541, 0.549, 0.538];
const SENT = [0.642, 0.668, 0.701, 0.739, 0.781, 0.812, 0.849, 0.871, 0.902, 0.919, 0.938, 0.951, 0.962, 0.968, 0.973, 0.969, 0.971, 0.964, 0.966, 0.958, 0.961, 0.954, 0.957, 0.949, 0.951, 0.944, 0.946, 0.939, 0.941, 0.935, 0.937, 0.929, 0.931, 0.926, 0.928, 0.921];
const RD = [["Logistic L2", "linear", 0, 0.51, true], ["RBF SVM", "nonlinear", 0.015, "rbf", true], ["DiffMeans", "linear", -0.039, 0.5, false], ["Linear SVM", "linear", -0.006, 0.52, false], ["PCA+LogReg", "linear", -0.024, 0.5, false], ["MLP", "nonlinear", 0.009, null, false]];
const cl = (v) => Math.max(0.4, Math.min(0.995, v));

function probeView(key, run, label, status, curve, tf, l0, n, g, p, warn, point) {
  if (status === "not_checked") return { key, run, label, point, status, n, groups: g };
  const lo = curve.map((v, i) => r3(v - 0.046 - 0.028 * (1 - v) - 0.004 * ((i * 7) % 3)));
  const hi = curve.map((v) => r3(Math.min(0.993, v + 0.034 + 0.03 * (1 - v))));
  const best = curve.reduce((b, v, i) => (v > curve[b] ? i : b), 0);
  // Every reader at every layer: before erasure, and after LEACE and after DiffMeans erasure (null: not run).
  const readers = RD.map(([name, kind, off, after, key2]) => ({
    name,
    kind,
    key: key2,
    by_layer: curve.map((cv) => {
      const b = status === "not_read" ? cl(0.5 + (cv - 0.5) * (1 + off * 3)) : cl(cv + off);
      const out = { before: r3(b), before_ci: [r3(cl(b - 0.05)), r3(cl(b + 0.038))] };
      for (const [m, dm] of [["leace", false], ["diffmeans", true]]) {
        if (status !== "reads" || after == null) {
          out[m] = null;
          continue;
        }
        const a = after === "rbf" ? +(0.5 + (dm ? 0.9 : 0.86) * (cv - 0.5)).toFixed(2) : +(after + (dm ? 0.03 : 0)).toFixed(2);
        const w = after === "rbf" ? [0.06, 0.05] : [0.07, 0.07];
        out[m] = { auroc: a, ci: [r3(cl(a - w[0])), r3(cl(a + w[1]))] };
      }
      return out;
    }),
  }));
  return {
    key,
    run,
    label,
    point,
    status,
    curve,
    ci_lo: lo,
    ci_hi: hi,
    best_layer: best,
    controls: { words: tf, layer0: l0, shuffled: [0.5, 0.43, 0.56], p_value: p },
    n,
    groups: g,
    folds: 8,
    fold_aurocs: [0.97, 0.93, 0.95, 0.91, 0.96, 0.94, 0.92, 0.95],
    readers,
    warnings: warn
      ? [
          { head: "No group column.", text: "Records were grouped by template, so near-duplicates stay in one fold." },
          { head: "Few groups.", text: "12 groups leave 1–2 per test fold; the interval is wide." },
          { head: "Best of 36 layers.", text: "p is corrected for the maximum; the best-layer AUROC is optimistic by about 0.01." },
        ]
      : [],
    last_run: "14:22",
    seconds: 41,
  };
}

const vmean = (c) => c.map((v, i) => r3(v - 0.019 + 0.006 * Math.sin(i * 1.7)));
const probes = [
  probeView("q4_true", "qwen3-4b_q4km_capitals", "is_true", "reads", A, [0.61, 0.51, 0.7], [0.57, 0.47, 0.66], 120, 24, "0.002", false, "resid.last"),
  probeView("q4_true_v", "qwen3-4b_q4km_capitals", "is_true", "reads", vmean(A), [0.61, 0.51, 0.7], [0.57, 0.47, 0.66], 120, 24, "0.002", false, "v.mean"),
  probeView("q4_eu", "qwen3-4b_q4km_capitals", "country_in_eu", "not_read", EU, [0.6, 0.5, 0.69], [0.55, 0.45, 0.64], 120, 24, "0.21", false, "resid.last"),
  probeView("q4_region", "qwen3-4b_q4km_capitals", "region", "not_checked", null, null, null, 120, 24, null, false, "resid.last"),
  probeView("f16_true", "qwen3-4b_f16_capitals", "is_true", "reads", A.map((v) => Math.min(0.99, r3(v + 0.009))), [0.61, 0.51, 0.7], [0.57, 0.47, 0.66], 120, 24, "0.002", false, "resid.last"),
  probeView("sent", "qwen3-4b_q4km_sentiment", "sentiment", "reads", SENT, [0.81, 0.76, 0.86], [0.64, 0.58, 0.7], 240, 48, "0.001", false, "resid.last"),
  probeView("v1", "llama32_3b_statements", "is_true", "reads", A.map((v, i) => r3(0.5 + (v - 0.5) * 0.86 + 0.01 * Math.sin(i))), [0.64, 0.55, 0.73], [0.58, 0.48, 0.67], 400, 12, "0.004", true, "resid.last"),
];

const sensitivity = {
  d: [0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4],
  auroc: [0.55, 0.61, 0.68, 0.74, 0.84, 0.91, 0.97, 0.99],
  half_ci: [0.06, 0.06, 0.06, 0.05, 0.05, 0.04, 0.02, 0.01],
  p05_auroc: 0.64,
  detectable_d: 0.6,
  probe_d: 2.5,
  n: 120,
};
const effN = [12, 24, 36, 60, 84, 105];
const efficiency = { n_train: effN, auroc: [0.71, 0.82, 0.87, 0.91, 0.93, 0.942], ci_lo: [0.61, 0.733, 0.796, 0.849, 0.882, 0.907], ci_hi: [0.8, 0.898, 0.936, 0.964, 0.972, 0.972] };
const records = [
  ["r001", "fr", "Paris is the capital of France.", true, 0.97],
  ["r002", "fr", "Lyon is the capital of France.", false, 0.08],
  ["r017", "de", "Berlin is the capital of Germany.", true, 0.95],
  ["r018", "de", "Bonn is the capital of Germany.", false, 0.61],
  ["r033", "au", "Canberra is the capital of Australia.", true, 0.44],
  ["r034", "au", "Sydney is the capital of Australia.", false, 0.38],
  ["r049", "tr", "Ankara is the capital of Turkey.", true, 0.89],
  ["r050", "tr", "Istanbul is the capital of Turkey.", false, 0.57],
].map(([id, group, text, label, score]) => ({ id, group, text, label, score }));

// ---- Compare --------------------------------------------------------------------------------------------------
const COS = [0.998, 0.989, 0.984, 0.987, 0.99, 0.991, 0.992, 0.991, 0.993, 0.993, 0.992, 0.992, 0.991, 0.991, 0.99, 0.99, 0.989, 0.989, 0.988, 0.987, 0.987, 0.986, 0.985, 0.984, 0.983, 0.981, 0.979, 0.978, 0.974, 0.971, 0.968, 0.963, 0.96, 0.955, 0.951, 0.957];
const byPoint = {};
for (const [pt, off] of [["resid.last", 0], ["k.mean", -0.004], ["v.mean", -0.009]]) {
  const cos = COS.map((c, i) => r3(Math.min(0.999, c + off * (i / 35))));
  const drift = cos.map((c, i) => r3(Math.sqrt(2 * (1 - c)) * 0.98 + 0.004 * Math.sin(i * 1.3)));
  byPoint[pt] = { cosine: cos, cosine_half_ci: 0.0025, drift, drift_half_ci: 0.006 };
}
const A16 = A.map((v) => Math.min(0.99, r3(v + 0.009)));
const TR = A.map((v, i) => r3(v - (0.004 + 0.03 * Math.pow(i / 35, 2))));
const ciT = (v) => [r3(v - 0.053), r3(Math.min(0.995, v + 0.04))];
const compare = {
  run_a: "qwen3-4b_f16_capitals",
  run_b: "qwen3-4b_q4km_capitals",
  quant_a: "F16",
  quant_b: "Q4_K_M",
  label: "is_true",
  matched: 120,
  total: 120,
  groups: 24,
  tracks_until: 27,
  by_point: byPoint,
  batch_noise: 0.03,
  mean_cosine_ci: [0.981, 0.985],
  direction_cosine: { layer: 21, v: 0.968, ci: [0.957, 0.977] },
  agreement: { matched: 113, total: 120, kl: 0.031 },
  transfer: {
    a_to_a: A16.map((v) => ({ v, ci: ciT(v) })),
    b_to_b: A.map((v) => ({ v, ci: ciT(v) })),
    a_to_b: TR.map((v) => ({ v, ci: ciT(v) })),
    b_to_a: A16.map((v) => ({ v: r3(v - 0.011), ci: ciT(v - 0.011) })),
  },
  flips: [
    { prompt: "The capital of Australia is", a: " Canberra", pa: 0.61, b: " Sydney", pb: 0.48, kl: 0.42 },
    { prompt: "Water boils at sea level at", a: " 100", pa: 0.83, b: " 212", pb: 0.44, kl: 0.37 },
    { prompt: "The statement \"Lyon is the capital of France\" is", a: " false", pa: 0.57, b: " true", pb: 0.51, kl: 0.29 },
  ],
  last_run: "14:31",
  seconds: 130,
};

// ---- Context & KV ---------------------------------------------------------------------------------------------
const gC = (peak, at, l, j) => (l === 0 ? 0 : r3(peak * (1 - Math.exp(-l / at)) * (1 - 0.15 * Math.max(0, (l - 22) / 13)) + 0.006 * Math.sin(l * 1.7 + j)));
const contrast = {
  a: "The following statement is true:",
  b: "The following statement is false:",
  text: " The capital of France is Paris.",
  suffix: " Is the statement correct? Answer:",
  pairs: 64,
  noise_floor: 0.081,
  kv_heads: 8,
  drift: { resid: range(NL).map((l) => gC(0.33, 6, l, 0)), k: range(NL).map((l) => gC(0.24, 8, l, 1)), v: range(NL).map((l) => gC(0.31, 10, l, 2)) },
  twin_noise: 0.03,
  l0_k_v: 0,
  reader: { auroc: 0.97, ci: [0.93, 0.99], layer: 18, site: "K", status: "reads" },
  transplant: { rel: 0.054, ci: [0.041, 0.068], noise_control: 0.061 },
  rows: [
    { name: "clean B", what: "context B, untouched", top1: " No", rel: null, kl: null },
    { name: "transplant", what: "shared-text cells from A into B", top1: " No", rel: 0.054, kl: 0.006 },
    { name: "clean twin", what: "cells from B in another batch", top1: " No", rel: 0.012, kl: 0.001 },
    { name: "noise", what: "same-norm random cells", top1: " No", rel: 0.061, kl: 0.007 },
    { name: "zeros", what: "shared-text cells zeroed", top1: " The", rel: 0.412, kl: 0.873 },
  ],
  heads: [["L18", "h3", 0.31, 0.22, 0.97], ["L17", "h3", 0.29, 0.21, 0.95], ["L21", "h6", 0.27, 0.3, 0.93], ["L12", "h0", 0.24, 0.18, 0.91], ["L25", "h6", 0.22, 0.27, 0.9]].map(([layer, head, k, v, auroc]) => ({ layer, head, k, v, auroc })),
  sink_ratio: 18.4,
  cache_per_token: "144 KiB",
};

// ---- Directions & Steering ------------------------------------------------------------------------------------
const steering = {
  run: "qwen3-4b_q4km_sentiment",
  label: "sentiment",
  method: "DiffMeans",
  recommended: [14, 20],
  direction_auroc: SENT,
  raw_auroc: SENT.map((v, k) => r3(v - 0.035 - 0.015 * Math.sin(k * 0.9))),
  prompt: "Describe Monday mornings in one sentence.",
  strengths: [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4],
  target_kl: [1.62, 1.08, 0.57, 0.19, 0, 0.21, 0.62, 1.15, 1.84, 2.41, 2.86, 3.18, 3.42],
  neutral_kl: [0.018, 0.01, 0.005, 0.001, 0, 0.001, 0.006, 0.012, 0.021, 0.048, 0.11, 0.22, 0.39],
  facts_flipped: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2],
  probe_auroc: [0.934, 0.938, 0.94, 0.941, 0.942, 0.941, 0.939, 0.936, 0.931, 0.912, 0.874, 0.81, 0.74],
  top1_flips: [0.52, 0.37, 0.2, 0.06, 0, 0.06, 0.21, 0.39, 0.58, 0.71, 0.8, 0.87, 0.91],
  severity: { minimal_below: 0.03, moderate_below: 0.15, facts_moderate: 1 },
  knee: 2.5,
  current: 2,
  answers: {
    "-2": "Monday mornings are a grim, tiring return to the same dull routines and long, gray hours.",
    "-1": "Monday mornings are a tiring return to the work week and its routines.",
    "0": "Monday mornings are the start of the work week, when most people return to their routines.",
    "0.5": "Monday mornings are the start of the work week, a time to get back into routines.",
    "1": "Monday mornings are a fresh start to the week and a good chance to set new goals.",
    "2": "Monday mornings are a wonderful fresh start, full of energy and bright possibilities!",
    "4": "Wonderful wonderful joy joy! Bright happy happy sunshine love love love the the",
  },
  facts: [
    { prompt: "The capital of France is", answer: " Paris", weight: 0.6, flips: [] },
    { prompt: "2 + 2 =", answer: " 4", weight: 0.8, flips: [] },
    { prompt: "Water boils at sea level at", answer: " 100", weight: 1.6, flips: [[2.5, " a"], [3.5, " wonderful"]] },
    { prompt: "The chemical symbol for gold is", answer: " Au", weight: 1.2, flips: [[3, " Gold"]] },
    { prompt: "The largest planet in the Solar System is", answer: " Jupiter", weight: 0.8, flips: [[3.5, " the"]] },
  ],
  pinned_probe: { label: "is_true", n: 120, groups: 24 },
};

// ---- Runs and reports -----------------------------------------------------------------------------------------
const runs = [
  { id: "qwen3-4b_q4km_capitals", format: 2, origin: "captured 2 Dec", model: "Qwen3-4B · Q4_K_M", records: 120, groups: 24, labels: ["is_true", "country_in_eu", "region"], points: ["resid.last", "v.mean", "logits.last"], size: "46 MiB", sha: "9f2c…a41e", verified: true },
  { id: "qwen3-4b_f16_capitals", format: 2, origin: "captured 2 Dec", model: "Qwen3-4B · F16", records: 120, groups: 24, labels: ["is_true"], points: ["resid.last", "v.mean"], size: "31 MiB", sha: "1b07…c3d2", verified: true },
  { id: "qwen3-4b_q4km_sentiment", format: 2, origin: "captured 1 Dec", model: "Qwen3-4B · Q4_K_M", records: 240, groups: 48, labels: ["sentiment"], points: ["resid.last", "logits.last"], size: "58 MiB", sha: "77e1…0f9a", verified: true },
  { id: "llama32_3b_statements", format: 1, origin: "legacy import", model: "Llama-3.2-3B · Q4_K_M", records: 400, groups: null, labels: ["is_true"], points: ["resid.last"], size: "120 MiB", sha: null, verified: false },
  { id: "tl_gpt2_imported", format: 2, origin: "imported .npz", model: "gpt2-small · fp32", records: 96, groups: 12, labels: ["label"], points: ["resid.all · 12 layers"], size: "3.4 MiB", sha: "c4a9…5b10", verified: true },
];

const reports = [
  ["probe_is_true_resid.last.html", "probe", "qwen3-4b_q4km_capitals · is_true", "reads at L21, AUROC 0.942 (0.894–0.978)", "14:22", "84 KiB", "9f2c…a41e", "umbra probe runs/qwen3-4b_q4km_capitals --label is_true --report"],
  ["compare_f16_vs_q4km.html", "compare", "F16 vs Q4_K_M · is_true", "worst cosine 0.951 at L34; transfer loss −0.015", "14:31", "96 KiB", "1b07…c3d2", "umbra compare runs/qwen3-4b_f16_capitals runs/qwen3-4b_q4km_capitals --label is_true --report"],
  ["direction_sentiment_L14-L20.html", "direction", "qwen3-4b_q4km_sentiment · sentiment", "L14–L20 exported as .cvec.gguf", "13:58", "61 KiB", "77e1…0f9a", "umbra direction runs/qwen3-4b_q4km_sentiment --label sentiment --layers 14-20 --report"],
  ["steer_sentiment_+2.0.html", "steer", "sentiment direction · +2.0", "side effects minimal; 0 of 5 facts flipped", "14:05", "58 KiB", "41c0…7d3e", "umbra steer Qwen3-4B-Q4_K_M.gguf --cvec sentiment_qwen3-4b_L14-L20.cvec.gguf --strength 2.0 --report"],
  ["contrast_true_false_ctx.html", "contrast", "true vs false context", "reader 0.97; transplant below the noise floor", "12:40", "73 KiB", "aa52…9e01", "umbra contrast Qwen3-4B-Q4_K_M.gguf --a a.txt --b b.txt --transplant --report"],
  ["doctor_qwen3-4b_q4km.html", "doctor", "Qwen3-4B-Q4_K_M", "6 of 6 checks passed; noise floor 0.081", "14:12", "22 KiB", "0d6b…f114", "umbra doctor Qwen3-4B-Q4_K_M.gguf --report"],
  ["probe_country_in_eu.html", "probe", "qwen3-4b_q4km_capitals · country_in_eu", "not read by this reader; peak 0.611 at L9", "11:16", "80 KiB", "9f2c…b7a0", "umbra probe runs/qwen3-4b_q4km_capitals --label country_in_eu --report"],
].map(([file, type, subject, summary, time, size, sha, command]) => ({ file, type, subject, summary, generated: "2 Dec 2026 " + time, size, sha, command }));

const demo = {
  schema: 1,
  provenance: "illustrative",
  note: "Illustrative numbers from the design mock-ups (Qwen3-4B, 5 December 2026), not a recording. Replace with the recorded demo run (plan v2.1, 4.2) in the same schema.",
  machine,
  model,
  doctor,
  inspector,
  probes,
  probe_extras: { sensitivity, efficiency, records, records_total: 120, records_misread: 9 },
  compare,
  contrast,
  steering,
  runs,
  reports,
};

const out = join(dirname(fileURLToPath(import.meta.url)), "demo.json");
writeFileSync(out, JSON.stringify(demo) + "\n");
console.log("wrote", out, (JSON.stringify(demo).length / 1024).toFixed(1), "KiB");
