// The shapes of the files `umbra demo` writes to public/data/umbra/ (umbra/src/umbra/demo.py). Only what the pages read.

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

export interface AuditPair {
  label: string;
  pairs: number;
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
  decode: { available: boolean; why?: string };
  false_alarms: Record<
    string,
    { label: string; flagged: number; messages: number; groups: number; train_groups: number; splits: number; clean_twins_flagged: number }
  >;
  words: {
    twins: { auroc: number; why: string };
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
    reader: { reader: string; site: string; step: number; threshold: number; folds: number; strength: { auroc: number; ci: Interval; pairs: number; groups: number } };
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
  pair: { name: string; label: string; pairs: number; groups: number };
  thresholds: { reads: number; does_not_read: number };
  mask: { mask: string; k?: number; guarantee: string; applied?: string; directions_found?: number };
  task?: string;
  rows: CertRow[];
  static: CertRow | null;
  cross?: { mask_fitted_on: string; label: string; reader: string; after: { auroc: number }; meaning: string };
  words: { twins: { auroc: number; why: string }; speaker_task?: { auroc: number | null; ci?: Interval; n_pos?: number; n_neg?: number } };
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
