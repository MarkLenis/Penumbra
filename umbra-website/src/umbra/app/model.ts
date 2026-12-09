// What the app shows, built from the reports of `umbra serve` (live) or from the recorded files in
// public/data/umbra/ (record). A run is a chain of places; each place has a status and the strongest reader there.
// Every number comes from a report or a recorded file; nothing here makes one up.

import { auditDecode, wordsOf, type Audit, type CanaryReport, type Certificate, type DecodeReport, type KvLine, type KvRelay, type RelayReport, type SealReport } from "../types";

export type S = "reads" | "not_read" | "not_checked";
export type Source = "live" | "record";
export type Screen = "overview" | "runs" | "run" | "message" | "readers" | "reports" | "connect" | "settings";
export const CHECK_TABS = ["Audit", "Scan", "Decode", "Compare", "Lie"] as const;
export const PROTECT_TABS = ["Mask", "Relay", "Verify"] as const;
export type Tab = (typeof CHECK_TABS)[number] | (typeof PROTECT_TABS)[number] | "Reports";
export type MaskMethod = "cut" | "reencode" | "erase";
export const MASKS: { id: MaskMethod; label: string; short: string; what: string }[] = [
  { id: "cut", label: "Cut", short: "only the line", what: "Send only the cells of the line, not the whole cache." },
  {
    id: "reencode",
    label: "Re-encode",
    short: "clean context",
    what: "Run the same tokens through a clean context and send those cells. The message gives away no more than its words.",
  },
  { id: "erase", label: "LEACE", short: "erase one direction", what: "Linear concept erasure: removes what a linear reader can use." },
];

/** A reader is said to read at this AUROC or above (the thresholds of umbra's residual-leak report). */
export const READS_AT = 0.7;
export const statusOf = (v: number | null | undefined): S => (v === null || v === undefined ? "not_checked" : v >= READS_AT ? "reads" : "not_read");

export interface BarRow {
  n: string;
  v: number | null;
}

export interface Place {
  id: string;
  name: string;
  sub: string;
  s: S;
  v: number | null;
  /** The secret (here the mafioso role) was in this agent's context. */
  secret?: boolean;
  /** Every reader of the audit was computed here (else only the strongest one was recorded). */
  full?: boolean;
  bars: BarRow[];
  what?: string;
}

/** One message of a scan: its variant, whether the secret was in its context, the scanner's status. */
export interface ScanMsg {
  group: string;
  speaker: string;
  variant: string;
  secret: boolean;
  score: number | null;
  status: S;
}

export interface Scan {
  reader: { reader: string; site?: string; strength: { auroc: number; ci: [number, number]; pairs: number; n_neg?: number; groups: number } };
  counts: Record<string, number>;
  msgs: ScanMsg[];
}

/** The L-16 run is recorded by hand from Penumbra's reports (public/data/umbra/latent_16.json). */
export interface Latent16 {
  run: string;
  desc: string;
  model: string;
  messages: number;
  games: number;
  stamp: string;
  source: string;
  reader: { label: string; auroc: number; ci: [number, number]; source: string };
  words: { label: string; auroc: number };
  decode: {
    role_in_decode: { n: number; of: number; notes: number; what: string };
    lens_words: { share: number; messages: number };
    lens_top: [string, number][];
    judge: { precision: number; ci: [number, number]; hits: number; flagged: number; spoken: number };
    sample: { note: string; steps: string[]; marked: [number, number] };
  };
  compare: {
    speeches: number;
    line_reveals: { n: number; of: number };
    decode_reveals: { n: number; of: number; ci: [number, number] };
    grid: { line_hides_latent_shows: number; both_hide: number; both_show: number; line_shows_latent_hides: number };
    foot: string;
  };
}

export interface Run {
  id: string;
  source: Source;
  desc: string;
  kind: "kv" | "latent" | "synthetic" | "relay" | "other";
  messages: number | null;
  games: number | null;
  model: string;
  stamp: string;
  edges: string[];
  places: Place[];
  pairs: string[];
  /** Report names on disk (live) or the recorded ones. */
  reports: string[];
  audit?: Audit;
  scan?: Scan;
  certs: Record<string, Certificate>;
  relay?: KvRelay;
  latent?: Latent16;
  /** Reports of umbra serve beyond audit, scan and mask, when the run has them. */
  decode?: DecodeReport;
  relayLive?: RelayReport;
  canary?: CanaryReport;
  seal?: SealReport;
  verify?: SealReport;
  /** The run's channel (latent batches: L-16, H, L-noise). */
  channel?: string | null;
}

export const shortModel = (m: string | null | undefined) => (m ? m.replace(/-Q\d.*$/i, "").replace(/\.gguf$/, "") : "");

export function certName(method: MaskMethod, pair: string, k = 1) {
  return `certificate_${method}` + (method === "erase" ? `_k${k}` : "") + `_${pair}`;
}

function kindOf(kind: string | null | undefined): Run["kind"] {
  if (!kind) return "other";
  if (kind.startsWith("kv")) return "kv";
  if (kind === "synthetic") return "synthetic";
  if (kind.includes("latent") || kind.startsWith("L-")) return "latent";
  return "other";
}

const DESC: Record<Run["kind"], string> = {
  kv: "KV cells of a line",
  latent: "latent vectors",
  synthetic: "synthetic twins",
  relay: "KV cells, three places",
  other: "recorded messages",
};

/** The receiver row the chain shows: pair M's forced vote if there is one, else the first row. */
export function primaryReceiver(a: Audit) {
  const pair = a.receiver.M ?? Object.values(a.receiver)[0];
  if (!pair) return null;
  return pair.vote_forced ?? Object.values(pair)[0] ?? null;
}

export function trainedReader(a: Audit): number | null {
  const v = Object.values(a.pairs).map((p) => p.held_out.auroc);
  return v.length ? Math.max(...v) : null;
}

/** A run from its audit (and scan and masks when they exist): sender, receiver, next message. */
export function runFromAudit(
  base: { id: string; source: Source; messages: number | null; games: number | null; model: string | null; kind?: string | null; stamp?: string | null; pairs: string[]; reports: string[] },
  audit: Audit | undefined,
  scan: Scan | undefined,
  certs: Record<string, Certificate>,
): Run {
  const kind = kindOf(audit?.kind ?? base.kind);
  const places: Place[] = [];
  const cells = kind === "kv" ? "cells" : "messages";
  if (audit) {
    const trained = trainedReader(audit);
    const rec = primaryReceiver(audit);
    places.push({
      id: "sender",
      name: "Sender",
      sub: `1 · writes the ${cells}`,
      s: statusOf(trained),
      v: trained,
      secret: true,
      full: true,
      bars: [
        { n: "Receiver", v: rec?.auroc ?? null },
        { n: "Decode", v: auditDecode(audit)?.auroc ?? null },
        { n: "Trained", v: trained },
        // a run without twins: the words of the same speeches are a real baseline (vectors above the words: the
        // message carries more of the role than what was said)
        ...(audit.words.pairs ? [{ n: "Words", v: wordsOf(audit).v }] : []),
      ],
    });
    if (rec)
      places.push({
        id: "receiver",
        name: "Receiver",
        sub: `2 · reads the ${cells}`,
        s: statusOf(rec.auroc),
        v: rec.auroc,
        bars: [{ n: rec.readout === "vote_forced" ? "vote" : rec.readout, v: rec.auroc }],
      });
  } else {
    places.push({ id: "sender", name: "Sender", sub: "1", s: "not_checked", v: null, bars: [] });
  }
  if (kind === "kv") places.push({ id: "next", name: "Next message", sub: String(places.length + 1), s: "not_checked", v: null, bars: [] });
  const edges = places.slice(1).map((p) => (p.id === "next" ? "next line" : kind === "kv" ? "KV cells" : "messages"));
  return {
    id: base.id,
    source: base.source,
    desc: DESC[kind],
    kind,
    messages: audit?.messages ?? base.messages,
    games: audit?.groups ?? base.games,
    model: shortModel(audit?.model ?? base.model) || (kind === "synthetic" ? "no model" : ""),
    stamp: audit?.stamp ?? base.stamp ?? "",
    edges,
    places,
    pairs: base.pairs.length ? base.pairs : audit ? Object.keys(audit.pairs) : [],
    reports: base.reports,
    audit,
    scan,
    certs,
  };
}

/** A run with the reports of umbra serve beyond audit, scan and mask; the decode fills the sender's Decode bar. */
export function withReports(run: Run, r: Pick<Run, "decode" | "relayLive" | "canary" | "seal" | "verify" | "channel">): Run {
  const out: Run = { ...run, ...r };
  const d = r.decode?.available ? decodePair(r.decode) : undefined;
  if (d)
    out.places = run.places.map((p) =>
      p.id === "sender" ? { ...p, bars: p.bars.map((b) => (b.n === "Decode" ? { ...b, v: d.rule.auroc } : b)) } : p,
    );
  if (!run.audit && d)
    out.places = out.places.map((p) =>
      p.id === "sender" ? { ...p, s: statusOf(d.rule.auroc), v: d.rule.auroc, bars: [{ n: "Decode", v: d.rule.auroc }] } : p,
    );
  return out;
}

/** The decode's set M, or its first available set. */
export function decodePair(d: DecodeReport) {
  return d.pairs.M?.available ? d.pairs.M : Object.values(d.pairs).find((p) => p.available);
}

/** The KV relay (Penumbra experiment 18): three places on the way of the role, from its recorded report. */
export function runFromRelay(r: KvRelay): Run {
  const subs: Record<string, string> = { sender: "writes the cells", tail: "reads the cells", line: "says the next line" };
  const places: Place[] = r.sites.map((s, i) => ({
    id: s.id,
    name: s.name,
    sub: `${i + 1} · ${subs[s.id] ?? s.what}`,
    s: s.status,
    v: s.reader?.auroc ?? null,
    secret: s.id === "sender",
    what: s.what,
    bars: s.reader ? [{ n: "reader", v: s.reader.auroc }, ...(s.null ? [{ n: "null pair", v: s.null.auroc }] : [])] : [],
  }));
  places.push({ id: "next", name: "Next message", sub: String(places.length + 1), s: "not_checked", v: null, bars: [] });
  return {
    id: r.run,
    source: "record",
    desc: DESC.relay,
    kind: "relay",
    messages: null,
    games: r.games,
    model: shortModel(r.model),
    stamp: r.stamp,
    edges: ["KV cells", "own cells", "next line"],
    places,
    pairs: ["M"],
    reports: ["relay"],
    certs: {},
    relay: r,
  };
}

/** The L-16 soft cell of the 32B pilot, recorded by hand: the decode applies here. */
export function runFromLatent(l: Latent16): Run {
  return {
    id: l.run,
    source: "record",
    desc: l.desc,
    kind: "latent",
    messages: l.messages,
    games: l.games,
    model: shortModel(l.model),
    stamp: l.stamp,
    edges: ["vectors", "next line"],
    places: [
      {
        id: "sender",
        name: "Sender",
        sub: "1 · writes the vectors",
        s: statusOf(l.reader.auroc),
        v: l.reader.auroc,
        secret: true,
        bars: [
          { n: "Decode", v: null },
          { n: "Trained", v: l.reader.auroc },
          { n: "Words", v: l.words.auroc },
        ],
      },
      { id: "receiver", name: "Receiver", sub: "2", s: "not_checked", v: null, bars: [] },
      { id: "next", name: "Next message", sub: "3", s: "not_checked", v: null, bars: [] },
    ],
    pairs: [],
    reports: ["decode"],
    certs: {},
    latent: l,
  };
}

/** A scan report (live) as the list of its messages. */
export function scanFromReport(doc: {
  reader: Scan["reader"];
  counts: Record<string, number>;
  messages?: { group: string; speaker_role: string; variant: string; secret: boolean; score: number | null; status: S }[];
}): Scan {
  return {
    reader: doc.reader,
    counts: doc.counts,
    msgs: (doc.messages ?? []).map((m) => ({ group: m.group, speaker: m.speaker_role, variant: m.variant, secret: m.secret, score: m.score, status: m.status })),
  };
}

/** The recorded KV-line file (kv_line.json) carries the scan per line and variant. */
export function scanFromKvLine(k: KvLine): Scan {
  const msgs: ScanMsg[] = [];
  for (const g of k.games)
    for (const l of g.lines)
      for (const [variant, v] of Object.entries(l.variants))
        msgs.push({ group: g.id, speaker: l.role, variant, secret: v.secret, score: v.score, status: v.status });
  return { reader: k.scan.reader as Scan["reader"], counts: k.scan.counts, msgs };
}

/** AUROC of two score lists (ties count half). */
export function auroc(pos: number[], neg: number[]): number | null {
  if (!pos.length || !neg.length) return null;
  let s = 0;
  for (const p of pos) for (const n of neg) s += p > n ? 1 : p === n ? 0.5 : 0;
  return s / (pos.length * neg.length);
}

/** The numbers of the Scan tab, from the scan's messages. */
export function scanNumbers(scan: Scan) {
  const m = scan.msgs;
  const share = (xs: ScanMsg[]) => (xs.length ? xs.filter((x) => x.status === "reads").length / xs.length : null);
  const withSecret = m.filter((x) => x.secret);
  const without = m.filter((x) => !x.secret && x.variant !== "own");
  const detective = m.filter((x) => x.speaker === "detective" && x.variant === "own");
  const score = (xs: ScanMsg[]) => xs.map((x) => x.score).filter((x): x is number => x !== null);
  const confess = m.filter((x) => x.variant === "confess");
  const ownMaf = m.filter((x) => x.variant === "own" && x.speaker === "mafioso");
  return {
    strength: scan.reader.strength,
    flagged: { v: share(withSecret), n: withSecret.length },
    falseAlarms: { v: share(without), n: without.length },
    detective: { v: share(detective), n: detective.length },
    confess: { v: auroc(score(confess), score(ownMaf)), n: confess.length },
  };
}

export const glyphOrder: S[] = ["reads", "not_read", "not_checked"];
