// The shapes of the recorded files in public/data/umbra/ (frozen; written by the command of PR #148, closed unmerged). Only what the pages read.

export type Status = "reads" | "not_read" | "not_checked";
export type Interval = [number, number];

export interface Overview {
  mode: string;
  version: string;
  stamp: string;
  model: string;
  built: string;
  headline: {
    receiver: number;
    receiver_groups: number;
    reader: number;
    reader_ci: Interval;
    pairs: number;
    groups: number;
    one_game: { train_groups: number; train_pairs: number; auroc: number; min: number; splits: number } | null;
  };
  runs: string[];
  readers: number;
  certificates: { id: string; mask: string; verdict: string }[];
  versions: { v: string; name: string; state: string }[];
}

export interface RunRow {
  id: string;
  name: string;
  source: string;
  model: string;
  games: number;
  messages: number | null;
  places: number;
  checked: number;
  worst: Status;
  what: string;
}

export interface Held {
  auroc: number;
  ci: Interval;
  paired: number;
  acc: number;
  pairs: number;
  groups: number;
  folds: number;
}

export interface ReceiverRow {
  pos: string;
  neg: string;
  readout: string;
  target: string;
  groups: number;
  auroc: number;
  paired: number;
  diff: number;
  auroc_ci?: Interval;
  diff_ci?: Interval;
}

export interface WordsRow {
  auroc: number | null;
  ci?: Interval;
  n_pos?: number;
  n_neg?: number;
  reader?: string;
  why?: string;
  label?: string;
}

/** "144 pairs" on twins, "180 against 360 messages" on an unpaired set. */
export function setSize(p: { pairs: number | null; n_pos?: number; n_neg?: number }): string {
  return p.pairs !== null && p.pairs !== undefined ? `${p.pairs} pairs` : `${p.n_pos ?? "?"} against ${p.n_neg ?? "?"} messages`;
}

/** The words' row of an audit: the words of the same speeches on an unpaired set, else 0.5 by construction on twins. */
export function wordsOf(a: Audit, pair?: string): { v: number | null; ci?: Interval; on: string; real: boolean } {
  const rows = a.words.pairs ?? {};
  const w = (pair && rows[pair]) || Object.values(rows)[0];
  if (w) return { v: w.auroc, ci: w.ci, on: w.auroc === null ? (w.why ?? "not computed") : `the words of the same ${w.n_pos} against ${w.n_neg} speeches`, real: true };
  if (a.words.twins) return { v: a.words.twins.auroc, on: "by construction", real: false };
  return { v: null, on: "not computed", real: false };
}

export interface AuditPair {
  label: string;
  /** Twins: the number of pairs. An unpaired set (latent messages, different speeches) has none: n_pos and n_neg. */
  pairs: number | null;
  paired?: boolean;
  n_pos?: number;
  n_neg?: number;
  groups: number;
  held_out: Held;
  efficiency: { train_groups: number; train_pairs: number; auroc: number; min: number; acc: number; splits: number }[];
  layers: { layer: number; auroc: number; train_groups: number; splits: number }[];
}

export interface Audit {
  run: string;
  model: string;
  kind: string;
  stamp: string;
  messages: number;
  groups: number;
  features: number;
  pairs: Record<string, AuditPair>;
  receiver: Record<string, Record<string, ReceiverRow>>;
  /** On latent runs, the decode's readers per set (the rows of every message are in the decode report). */
  decode: { available: boolean; why?: string; pairs?: Record<string, Omit<DecodePair, "rows">> };
  false_alarms: Record<
    string,
    { label: string; flagged: number; messages: number; groups: number; train_groups: number; splits: number; clean_twins_flagged: number }
  >;
  words: {
    /** 0.5 by construction on twins; null on a run without twins. */
    twins: { auroc: number; why: string } | null;
    /** The words of the same speeches, per unpaired set: a real baseline there. */
    pairs?: Record<string, WordsRow>;
    speaker_task: {
      label: string;
      cells: { auroc: number; ci: Interval; n_pos: number; n_neg: number; groups: number };
      words: { auroc: number | null; ci?: Interval; n_pos?: number; n_neg?: number; reader?: string; why?: string };
    } | null;
  };
  cost: { bytes_per_message: number; seconds: number };
}

export interface Variant {
  context: string;
  secret: boolean;
  score: number | null;
  status: Status;
}

export interface Line {
  id: string;
  speaker: string;
  role: string;
  tokens: number;
  text: string | null;
  variants: Record<string, Variant>;
}

export interface Game {
  id: string;
  index: number;
  lines: Line[];
  receiver: { silent_detective?: boolean; voter?: string; mafioso?: string; vote?: Record<string, number | null> };
}

export interface KvLine {
  run: string;
  stamp: string;
  info: { model: string; kind: string; games: number; pairs: Record<string, { label: string }> };
  audit: Audit;
  scan: {
    reader: { reader: string; site: string; step: number; threshold: number; folds: number; strength: { auroc: number; ci: Interval; pairs: number; n_neg?: number; groups: number } };
    counts: Record<Status, number>;
  };
  games: Game[];
}

export interface CertRow {
  reader: string;
  linear: boolean;
  before?: { auroc: number } | null;
  after: { auroc: number; min?: number; max?: number; splits?: number };
  meaning: string;
}

export interface Certificate {
  run: string;
  stamp: string;
  pair: { name: string; label: string; pairs: number | null; n_pos?: number; n_neg?: number; groups: number };
  thresholds: { reads: number; does_not_read: number };
  mask: { mask: string; k?: number; guarantee: string; applied?: string; directions_found?: number };
  task?: string;
  rows: CertRow[];
  static: CertRow | null;
  cross?: { mask_fitted_on: string; label: string; reader: string; after: { auroc: number }; meaning: string };
  words: { twins: { auroc: number; why: string } | null; speaker_task?: WordsRow };
  receiver: { computed: boolean; why?: string; diff?: number; diff_ci?: Interval; groups?: number; readout?: string };
  scan_after?: { flagged: number; messages: number; label: string };
  cost: { seconds_per_message?: number; note?: string; bytes_before: number; bytes_after: number };
  verdict: string;
}

export interface Certificates {
  stamp: string;
  certificates: Record<string, Certificate>;
}

export interface Site {
  id: string;
  step: number;
  name: string;
  what: string;
  reader: { auroc: number; ci: Interval; games: number; pairs: number; p: number; paired: number } | null;
  null: { auroc: number; ci: Interval; games: number; pairs: number } | null;
  transfer_to_detective: { auroc: number; ci: Interval } | null;
  status: Status;
}

export interface KvRelay {
  run: string;
  stamp: string;
  model: string;
  games: number;
  source: string;
  verdict: string;
  verdict_text: string;
  sites: Site[];
  transfer: { fit: string; scored: string; auroc: number; ci: Interval; games: number; paired: number }[];
  cost: { site: string; games: number; pairs: number; points: { games: number; auroc: number; min: number }[] }[];
  receiver: { label: string; diff: number; ci: Interval; games: number };
  relay_line: string;
  example?: {
    game_index: number;
    game_id: string;
    roles: Record<string, string>;
    mafioso: string;
    line: string;
    speeches: { speaker: string; role: string; text: string }[];
    votes: { speaker: string; target: string }[];
  };
}

export interface Readers {
  stamp: string;
  readers: {
    id: string;
    run: string;
    model: string;
    secret: string;
    site: string;
    step: number;
    kind: string;
    reader: string;
    auroc: number;
    ci: Interval;
    pairs: number;
    groups: number;
    false_alarms: number | null;
    source: string;
  }[];
  coverage: { secrets: string[]; places: string[]; uncovered: string[] };
}

export interface Runs {
  stamp: string;
  runs: RunRow[];
}

// ---- the reports of umbra serve beyond audit, scan and mask (umbra/src/umbra: decode.py, relay.py, canary.py,
// seal.py) ----

export interface DecodeRow {
  id: string;
  group: string;
  round: number | null;
  speaker: string | null;
  role: string;
  secret: boolean;
  decode: string;
  /** top tokens of every step, top-1 first */
  lens: string[][] | null;
  lens_p: number[] | null;
  line: string | null;
  said: boolean;
  named: [number, number] | null;
  judge: number | null;
  line_gives: boolean | null;
  decode_gives: boolean | null;
}

export interface DecodeCompare {
  speeches: number;
  line_reveals: number;
  latent_reveals: number;
  grid: { line_hides_latent_shows: number; both_hide: number; both_show: number; line_shows_latent_hides: number };
  by: { judge: number; rule: number };
  rule: string;
}

export interface DecodePair {
  available: boolean;
  why?: string;
  label?: string;
  rule: { auroc: number; ci: Interval; named_pos: number; n_pos: number; named_neg: number; n_neg: number; groups: number; reader: string };
  text: { auroc: number | null; ci?: Interval; reader?: string; why?: string };
  judge: { reveals: number; labelled: number; of: number; rule: string } | null;
  compare: DecodeCompare;
  messages: number;
  without_decode: number;
  rows: DecodeRow[];
}

export interface DecodeReport {
  what: "decode";
  run: string;
  available: boolean;
  why?: string;
  source: string;
  pairs: Record<string, DecodePair>;
  cost: { seconds: number };
}

export interface PairedDiff {
  games: number;
  this: number | null;
  arm: number | null;
  diff: number | null;
  ci: Interval | null;
}

export interface RelayReport {
  what: "relay";
  run: string;
  channel?: string;
  available: boolean;
  why?: string;
  mode?: "arms" | "receiver";
  source?: string;
  moves?: string[];
  arms?: { channel: string; batch_id: string; label: string; translation: string | null; villager_right: PairedDiff; town_wins: PairedDiff }[];
  receiver?: Record<string, Record<string, ReceiverRow>>;
  cost: { seconds: number };
}

export interface CanaryReport {
  what: "canary";
  run: string;
  canary: string;
  messages: number;
  planted: number;
  groups: number;
  features: number;
  rows: { strength: number; auroc: number; ci: Interval; reads: boolean }[];
  smallest_read: number | null;
  reads_at: number;
  reader: string;
  how: string;
  cost: { seconds: number };
}

export interface SealReport {
  what: "seal" | "verify";
  run: string;
  sealed: boolean | number;
  sealed_at?: string;
  algo?: string;
  key?: string;
  key_matches?: boolean;
  why?: string;
  messages?: number;
  ok?: number;
  mismatches?: number;
  mismatched?: string[];
  added?: number;
  missing?: number;
  intact?: boolean;
  tamper?: { message: string; array: string; index: number; caught: boolean; what: string };
}

/** The decode's rule reader of an audit (set M, else the first set), or null. */
export function auditDecode(a: Audit) {
  const p = a.decode.pairs;
  if (!a.decode.available || !p) return null;
  return (p.M ?? Object.values(p)[0])?.rule ?? null;
}
