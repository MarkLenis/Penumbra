// The client of `umbra serve` (umbra/src/umbra/server.py). The service runs on the user's machine; the page talks to
// it from localhost only (the service sends CORS headers to localhost and 127.0.0.1 and to nothing else).

import type { Audit } from "./types";

export const DEFAULT_API = "http://127.0.0.1:8765";

/** The checks `umbra serve` runs as background jobs (umbra/src/umbra/service.py, CHECKS). */
export type ServiceCheck = "audit" | "scan" | "mask" | "seal" | "verify";

export interface RunInfo {
  id: string;
  messages: number | null;
  kinds: string[] | null;
  model: string | null;
  stamp: string | null;
  games: number | null;
  pairs: string[];
  reports: string[];
}

export interface Job {
  id: string;
  check: string;
  run: string;
  args?: Record<string, unknown>;
  status: "running" | "done" | "failed";
  report: string;
  started: number;
  seconds: number | null;
  error: string | null;
}

async function call<T>(base: string, path: string, init?: RequestInit, timeoutMs = 8000): Promise<T> {
  const ctl = new AbortController();
  const t = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetch(base.replace(/\/$/, "") + path, { ...init, signal: ctl.signal });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((body as { error?: string }).error ?? `${r.status}`);
    return body as T;
  } finally {
    clearTimeout(t);
  }
}

export const api = {
  health: (base: string) => call<{ service: string; version: string; runs: number; running: number }>(base, "/api/health", undefined, 2500),
  runs: (base: string) => call<{ runs: RunInfo[] }>(base, "/api/runs").then((x) => x.runs),
  audit: (base: string, run: string) => call<Audit>(base, `/api/runs/${encodeURIComponent(run)}/reports/audit`),
  start: (base: string, run: string, args: Record<string, number> = {}) =>
    call<Job>(base, `/api/runs/${encodeURIComponent(run)}/audit`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(args),
    }),
  job: (base: string, id: string) => call<Job>(base, `/api/jobs/${encodeURIComponent(id)}`),
  html: (base: string, run: string, name = "audit") =>
    `${base.replace(/\/$/, "")}/reports/${encodeURIComponent(run)}/${encodeURIComponent(name)}.html`,
  /** Any saved report of a run (audit, scan, certificate_<mask>...). */
  report: <T = unknown>(base: string, run: string, name: string) =>
    call<T>(base, `/api/runs/${encodeURIComponent(run)}/reports/${encodeURIComponent(name)}`, undefined, 20000),
  /** Start a check on a run: a background job on the service. */
  check: (base: string, run: string, check: ServiceCheck, args: Record<string, string | number> = {}) =>
    call<Job>(base, `/api/runs/${encodeURIComponent(run)}/${check}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(args),
    }),
};
