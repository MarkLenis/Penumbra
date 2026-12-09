// The view models the screens draw. demo.json holds one of each (SCHEMA.md); in live mode data/live.ts builds them
// from the answers of `umbra serve`. A screen never reads the API's JSON directly.

export type Status = "reads" | "not_read" | "not_checked";
export type Triple = [number, number, number]; // value, CI low, CI high

export interface Machine {
  gpu: string;
  vram_used_mib: number;
  vram_total_mib: number;
  queue: { text: string; pct: number; tail: string } | null;
  runs_dir: string;
  runs_size: string;
  reports_dir: string;
  lens_cache: { path: string; size: string; models: number };
  demo_pack: string;
}

export interface Model {
  name: string;
  quant: string;
  file: string;
  path: string;
  size: string;
  arch: string;
  arch_supported: boolean;
  layers: number;
  d_model: number;
  heads_q: number;
  heads_kv: number;
  vocab: number;
  tied_embeddings: boolean;
  gpu_layers: number;
  vram_mib: number;
  runtime: string;
  n_ctx: number;
  flash_attn: boolean;
  recent: { file: string; size: string; arch: string; supported: boolean }[];
}

export interface Doctor {
  passed: number;
  total: number;
  ran_at: string;
  seconds: number;
  noise_floor: number;
  typical: { what: string; lo: number; hi: number } | null;
  checks: { name: string; what: string; measured: string; result: string }[];
}

export interface Token {
  t: string;
  role: "system" | "user" | "assistant";
  /** A token of the chat template's markup (<|im_start|>user, the empty think block...), not of the texts. */
  tmpl?: boolean;
  /** A generated token of the model's thinking: the <think> block, its tags included. */
  think?: boolean;
  id: number;
  k: number;
  v: number;
  p?: number;
}

export interface LensRow {
  tok: string;
  p: number;
  noise: number;
  p_target: number;
  entropy: number;
}

export interface Lens {
  target: string;
  rows: LensRow[];
  top5: [string, number][];
  kv_by_layer: [number, number][];
  /** Live mode: other tokens followed at every layer of the same step (POST /api/inspect/lens with track), for
   * example the true answer next to the one the model said. */
  track?: { token: string; probs: number[] }[];
}

export interface Inspector {
  system: string;
  user: string;
  max_tokens: number;
  temperature: number;
  tok_per_s: number;
  tokens: Token[];
  lens: Record<string, Lens>;
  selected: number;
  pinned: number;
  lens_seconds: number;
  lens_device: string;
  /** The prompt went through the model's chat template (default) or as raw text (the few-shot examples). */
  chat?: boolean;
  /** Live mode: the server's session of this answer, which the lens is computed from. */
  session?: string;
  /** Live mode: a saved probe of the loaded model read at every token of the answer (POST /api/inspect/probe). */
  probe_shade?: ProbeShade;
}

export interface ProbeShade {
  session: string;
  run: string;
  label: string;
  positive: string;
  /** The other class's value, when the server names it. */
  negative?: string;
  layer: number;
  auroc: number | null;
  n_records: number;
  /** +1 and -1 are the means of the two classes on the run's records; above 0 reads as the positive class. */
  scores: number[];
}

export interface ReaderAfter {
  auroc: number;
  ci: [number, number];
}

export interface Reader {
  name: string;
  kind: string;
  key: boolean;
  by_layer: { before: number; before_ci: [number, number]; leace: ReaderAfter | null; diffmeans: ReaderAfter | null }[];
}

export interface Warning {
  head: string;
  text: string;
}

export interface ProbeView {
  key: string;
  run: string;
  label: string;
  point: string;
  status: Status;
  n: number;
  groups: number;
  curve?: number[];
  ci_lo?: number[];
  ci_hi?: number[];
  best_layer?: number;
  controls?: { words: Triple; layer0: Triple; shuffled: Triple; p_value: string };
  folds?: number;
  fold_aurocs?: number[];
  readers?: Reader[];
  warnings?: Warning[];
  last_run?: string;
  seconds?: number;
}

export interface ProbeExtras {
  sensitivity: { d: number[]; auroc: number[]; half_ci: number[]; p05_auroc: number; threshold_label?: string; detectable_d: number | null; probe_d: number | null; n: number };
  efficiency: { n_train: number[]; auroc: number[]; ci_lo: number[]; ci_hi: number[]; unit?: string };
  records: { id: string; group: string; text: string; label: boolean; score: number }[];
  records_total: number;
  records_misread: number;
}

export interface Transfer {
  v: number;
  ci: [number, number];
}

export interface Compare {
  run_a: string;
  run_b: string;
  quant_a: string;
  quant_b: string;
  label: string;
  matched: number;
  total: number;
  groups: number;
  tracks_until: number | null;
  by_point: Record<string, { cosine: number[]; cosine_half_ci: number; drift: number[]; drift_half_ci: number }>;
  batch_noise: number | null;
  mean_cosine_ci: [number, number];
  direction_cosine: { layer: number; v: number; ci: [number, number] } | null;
  agreement: { matched: number; total: number; kl: number } | null;
  transfer: { a_to_a: Transfer[]; b_to_b: Transfer[]; a_to_b: Transfer[]; b_to_a: Transfer[] };
  flips: { prompt: string; a: string; pa: number; b: string; pb: number; kl: number }[];
  last_run: string;
  seconds: number;
  verdict?: string;
  warnings?: Warning[];
}

export interface Contrast {
  a: string;
  b: string;
  text: string;
  suffix: string;
  pairs: number;
  kv_heads: number;
  drift: { resid: number[]; k: number[]; v: number[] };
  twin_noise: number | null;
  l0_k_v: number;
  reader: { auroc: number; ci: [number, number]; layer: number; site: string; status: Status } | null;
  transplant: { rel: number; ci: [number, number]; noise_control: number };
  rows: { name: string; what: string; top1: string; rel: number | null; kl: number | null }[];
  heads: { layer: string; head: string; k: number; v: number; auroc: number }[];
  sink_ratio: number | null;
  cache_per_token: string | null;
  noise_floor: number;
  verdict?: string;
  warnings?: Warning[];
}

export interface Steering {
  run: string;
  label: string;
  method: string;
  recommended: [number, number];
  direction_auroc: number[];
  raw_auroc: number[];
  prompt: string;
  strengths: number[];
  target_kl: number[];
  neutral_kl: number[];
  facts_flipped: number[];
  probe_auroc: number[];
  top1_flips: number[];
  severity: { minimal_below: number; moderate_below: number; facts_moderate: number };
  knee: number | null;
  /** Side-effect level per strength as the backend judged it; without it the thresholds above decide. */
  levels?: ("minimal" | "moderate" | "high")[];
  /** How the vector was applied: added on every layer of the window, or clamped where the probe reads the wrong side. */
  mode?: "add" | "clamp";
  verdict?: string;
  warnings?: Warning[];
  cvec_path?: string;
  current: number;
  answers: Record<string, string>;
  /** Several target prompts in one sweep: the answer to each at every strength (keys as in answers). */
  grid?: { prompt: string; answers: Record<string, string> }[];
  /** A probe read at the last token of each target prompt, without the vector and at every strength (keys as in
   * answers), when the sweep was asked for one. units "class_means": +1 and -1 are the means of the probe's two classes. */
  probe?: { run: string; label: string; layer: number; read_layer: number; units: string; base: number[]; by_strength: Record<string, number[]> };
  facts: { prompt: string; answer: string; weight: number; flips: [number, string][] }[];
  pinned_probe: { label: string; n: number; groups: number } | null;
}

export interface Run {
  id: string;
  format: number;
  origin: string;
  model: string;
  records: number;
  groups: number | null;
  labels: string[];
  points: string[];
  size: string;
  sha: string | null;
  verified: boolean;
}

export interface Report {
  file: string;
  type: string;
  subject: string;
  summary: string;
  generated: string;
  size: string;
  sha: string;
  command: string;
  run?: string;
  url?: string;
  json?: string;
}

export interface Pack {
  schema: number;
  provenance: "illustrative" | "recorded" | "live";
  note: string;
  machine: Machine;
  model: Model | null;
  doctor: Doctor | null;
  inspector: Inspector | null;
  probes: ProbeView[];
  probe_extras: ProbeExtras | null;
  compare: Compare | null;
  contrast: Contrast | null;
  steering: Steering | null;
  runs: Run[];
  reports: Report[];
}
