// The client of `umbra serve` (umbra/src/umbra/server.py). The service runs on the user's machine; the page talks to
// it from localhost only (the service sends CORS headers to localhost and 127.0.0.1 and to nothing else).

import type { Audit } from "./types";

export const DEFAULT_API = "http://127.0.0.1:8765";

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
  html: (base: string, run: string) => `${base.replace(/\/$/, "")}/reports/${encodeURIComponent(run)}/audit.html`,
};
