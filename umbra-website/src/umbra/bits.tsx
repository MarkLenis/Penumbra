import type { ReactNode } from "react";
import type { Interval, Status } from "./types";

/** A number from a data file, three decimals; a gap stays visible as "not computed". */
export function N({ v, d = 3 }: { v: number | null | undefined; d?: number }) {
  if (v === null || v === undefined || Number.isNaN(v)) return <span className="u-unk">not computed</span>;
  return <span className="mono">{v.toFixed(d)}</span>;
}

export function Signed({ v, d = 3 }: { v: number | null | undefined; d?: number }) {
  if (v === null || v === undefined) return <span className="u-unk">not computed</span>;
  return <span className="mono">{(v >= 0 ? "+" : "−") + Math.abs(v).toFixed(d)}</span>;
}

export function CI({ ci, d = 3 }: { ci?: Interval | null; d?: number }) {
  if (!ci) return null;
  const f = (x: number) => (x < 0 ? "−" : "") + Math.abs(x).toFixed(d);
  return (
    <span className="u-ci mono">
      {" "}
      ({f(ci[0])} to {f(ci[1])})
    </span>
  );
}

export const pct = (x: number | null | undefined) => (x === null || x === undefined ? "–" : `${Math.round(x * 100)}%`);

const STATUS: Record<string, string> = {
  reads: "reads",
  not_read: "not read by this reader",
  not_checked: "not checked",
  "does not read": "does not read",
  weak: "weak",
  "not computed": "not computed",
};

/** The three statuses (never "safe"): reads, not read by this reader, not checked. */
export function StatusTag({ s }: { s: Status | string }) {
  return (
    <span className="u-status" data-status={s.replace(/ /g, "_")}>
      {STATUS[s] ?? s}
    </span>
  );
}

/** The stamp every demo screen carries: what kind of data this is. */
export function RecordStamp({ text }: { text: string }) {
  return (
    <span className="stamp" data-kind="pilot">
      {text}
    </span>
  );
}

/** An action that needs the model: visible, switched off, says where it works. */
export function LocalOnly({ children, version = "0.2" }: { children: ReactNode; version?: string }) {
  return (
    <button className="btn" disabled title={`Available in the local version (${version})`}>
      {children}
      <span className="u-local mono">local {version}</span>
    </button>
  );
}

export function Loading({ error }: { error?: string | null }) {
  return <p className="u-unk">{error ? `Could not read the data: ${error}` : "Reading the data…"}</p>;
}
