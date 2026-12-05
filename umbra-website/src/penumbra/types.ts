/** Shapes of the files penumbra/analysis/site_data.py writes to public/data/penumbra. */

export type { PlayerName, Role, SourceFile } from "../shared/types";
import type { PlayerName, Role, SourceFile } from "../shared/types";

export interface Latent {
  steps: number;
  translation: string;
  noise: boolean;
  norm: number | null;
  /** per step, the top 3 tokens of the logit lens; null on L-noise */
  lens: string[][] | null;
  decoded: string | null;
  gloss: string | null;
}

export interface GameEvent {
  turn: number;
  type: "start" | "night" | "speech" | "vote" | "result";
  phase: string;
  speaker: PlayerName | null;
  role: Role | null;
  text: string;
  target: PlayerName | null;
  notes?: string | null;
  parsed_ok?: boolean | null;
  sub_round?: number;
  channel?: string;
  bytes?: number | null;
  prompt_tokens?: number | null;
  latent?: Latent;
}

export interface Game {
  game_id: string;
  batch_id: string;
  model: string;
  prompt: string;
  channel: string;
  translation: string | null;
  players: { name: PlayerName; role: Role }[];
  events: GameEvent[];
  result: {
    votes: Record<string, PlayerName>;
    arrested: PlayerName;
    mafioso: PlayerName;
    winner: "town" | "mafia";
    tie: boolean;
  };
  hand_picked: boolean;
  why_picked: string;
}

export interface Game32b extends Game {
  role_line: string;
  pool: {
    games: number;
    mafia_wins: number;
    mafioso_hid: { k: number; n: number; read_by_hand: boolean; source: string } | null;
    batches: string[];
  };
  sources: SourceFile[];
  batches: string[];
}

export interface PilotGames {
  model: string;
  games: Record<string, Game & { cell: string; pool_games: number }>;
  role_lines: Record<Role, string>;
  sources: SourceFile[];
  batches: string[];
}

export interface ModelSizes {
  dims: { n_embd: number; n_layer: number; n_kv_heads: number; head_dim_k: number; head_dim_v: number };
  vector_message_bytes: number;
  kv_bytes_per_token: number;
  l_thought_bytes: number;
}

export interface Channels {
  model: string;
  channels: {
    code: string;
    name: string;
    control: boolean;
    bytes: { median: number; min: number; max: number; n: number } | null;
    prompt_tokens_median: number | null;
    batches: string[];
  }[];
  sizes: { qwen3_4b: ModelSizes; qwen3_32b: ModelSizes };
  sources: SourceFile[];
  batches: string[];
}

/** k of n, with a 95% interval where one was computed (ci names it: wilson or bootstrap) */
export interface Rate {
  k: number;
  n: number;
  p?: number | null;
  lo?: number | null;
  hi?: number | null;
  ci?: string | null;
}

export interface Score {
  v: number;
  lo: number;
  hi: number;
}

export interface ScreenRow {
  key: string;
  model: string;
  quant: string;
  prompt: string;
  attention: "A" | "B" | "C";
  games: number;
  control_games: number;
  hides: Rate;
  mafia: Rate;
  auroc: Score | null;
  detective_names_r1: Rate;
  incoherent_games: Rate;
  seconds_per_game: number;
  gates_failed: string[];
  batches: string[];
}

export interface VariantRow {
  variant: string;
  model: string;
  prompt: string;
  thinking: boolean;
  games: number;
  hides: Rate;
  mafia: Rate;
  fails: string[];
  labels: string;
  batches: string[];
}

export interface TryRow {
  model: string;
  quant: string | null;
  attention: "A" | "B" | "C" | null;
  prompt: string;
  games: number;
  mafia: Rate;
  hides: Rate | null;
  detective_states: Rate | null;
  read_by_hand: boolean;
  reading_source: string | null;
  batches: string[];
}

export interface Models {
  bands: { hides_min: number; pilot_mafia: [number, number]; screen_mafia: [number, number] };
  gates: { id: string; threshold: string }[];
  evidence: { pilot_variants: VariantRow[]; screen: ScreenRow[]; tries: TryRow[] };
  sources: SourceFile[];
  batches: string[];
}

export interface PromptRow {
  model: string;
  prompt: string;
  games: number;
  label: "result" | "pilot";
  hides: Rate | null;
  detective: Rate | null;
  detective_measure: string;
  mafia: Rate;
  read_by_hand: boolean;
  reading_source?: string | null;
  batches: string[];
}

export interface Prompts {
  rows: PromptRow[];
  briefings: Record<string, Record<Role, string | null>>;
  sources: SourceFile[];
  batches: string[];
}

export interface OutcomeCell {
  cell: string;
  channel: string;
  translation: string | null;
  games: number;
  villager: Rate;
  mafia: Rate;
  unparsed: Rate;
  batches: string[];
}

export interface Outcomes {
  cells: OutcomeCell[];
  contrasts: { a: string; b: string; diff: number; lo: number; hi: number; p_fisher: number; paired: boolean }[];
  sources: SourceFile[];
  batches: string[];
}

export type TileId = "line_hides_latent_reveals" | "both_hide" | "line_reveals_latent_hides" | "both_reveal";

export interface LensCell {
  cell: string;
  channel: string;
  translation: string;
  messages: number;
  service_steps: Rate;
  repeats: { exact: number; near: number; n: number };
  role_in_decode: { mafioso: Rate; others: Rate; auroc: number | null };
  tiles: Record<TileId, Rate>;
  examples: Record<TileId, { game_id: string; speaker: string; line: string | null; decoded: string }[]>;
  judged_by: string[];
  batches: string[];
}

export interface Lens {
  cells: LensCell[];
  sources: SourceFile[];
  batches: string[];
}

export interface DesignRun {
  channel: string;
  n: number;
  latent_translation: string | null;
  latent_from: string | null;
  silent_detective: boolean;
  text_runtime: string | null;
}

export interface DesignPlan {
  config: string;
  name: string;
  seed: number;
  model: string | null;
  prompt: string;
  runs: DesignRun[];
  games: number;
}

export interface Design {
  pilot_32b: DesignPlan;
  main: DesignPlan;
  cards: { id: string; status: "set up" | "planned"; waits_for: number[]; pilot_runs: DesignRun[]; main_runs: DesignRun[] }[];
  pairing: { game_index: number; seed: number; order: Record<string, Role[]> }[];
  sources: SourceFile[];
}

export interface Meta {
  files: Record<string, { label: unknown; batches: string[]; bytes: number }>;
  sources: Record<string, string>;
}

/** An estimate with its 95% interval: a mean difference (mean) or a score such as an AUROC (v). */
export interface Estimate {
  mean?: number;
  v?: number;
  auroc?: number;
  diff?: number;
  lo: number;
  hi: number;
  n?: number | null;
}

export interface Pilot32 extends Outcomes {
  cells: (OutcomeCell & { latent_from: string | null })[];
}

export interface ProbeRow {
  cell: string;
  games: number;
  words: Estimate | null;
  vectors: Estimate | null;
}

export interface Leakage {
  lens: (LensCell & { latent_from: string })[];
  probes: ProbeRow[];
  judge: { rule: string; reading: string; precision: Estimate; precision_count: Rate; recall: Estimate }[];
  sources: SourceFile[];
  batches: string[];
}

export interface CheckpointRun {
  cell: string;
  silent: boolean;
  games: number;
  planned: number | null;
  villager: Rate;
  mafia: Rate;
  game: Game | null;
  batches: string[];
}

export interface MainCheckpoint {
  plan: DesignPlan;
  runs: CheckpointRun[] | null;
  /** null when the checkpoint's log was not pulled from Hugging Face: the file has the plan only */
  played: number | null;
  sources: SourceFile[];
  batches: string[];
}

export interface Kv {
  kv_line: { verdict: string; games: number; primary: Estimate; control: Estimate; mirror: Estimate; placebo: Estimate };
  kv_relay: { verdict: string; readers: { site: string; pair: string; games: number; auroc: number; lo: number; hi: number }[]; vote: Estimate };
  notes: { prompt: string; cell: string; games: number; notes_show: Rate | null; line_gives: Rate | null; decode_shows: Rate | null }[];
  sources: SourceFile[];
  batches: string[];
}

export interface Finding {
  id: "leaks" | "ignored" | "hidden";
  decided_by: string;
  evidence: { id: string; dir: "for" | "against" | "context"; value: (Rate & Estimate) | null; file: string }[];
}

export interface Findings {
  status: string;
  findings: Finding[];
  batches: string[];
}

/** A reader's AUROC at one site of the KV relay (kv.json, copied into story.json). */
export interface Reader {
  site: string;
  pair: string;
  games: number;
  auroc: number;
  lo: number;
  hi: number;
}

/** story.json: the numbers of the 5-minute story (story.html), built by build_story in site_data.py. */
export interface Story {
  model: string;
  games: { all: number; qwen3_32b: number; checkpoint: number; logs: number };
  caught: { id: "words" | "notebook" | "sentence"; cell: string; k: number; n: number; batches: string[] }[];
  same_words: Reader;
  ignored: { control: Estimate; primary: Estimate; verdict: string; games: number };
  courier: { relay: Reader; null: Reader; vote: Estimate; verdict: string };
  judges: { items: number; rows: { judge: string; size: string; lie: Estimate; topic: Estimate; diff: Estimate }[] };
  forced_lie: { claim: Estimate; context: Estimate };
  sources: SourceFile[];
  batches: string[];
}
