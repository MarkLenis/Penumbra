// Where the screens get their numbers. `umbra serve` answers GET /api/health with mode "live" or "demo"; in demo mode,
// or with no server at all (the static site), the screens draw the recorded demo pack (demo/demo.json). In live mode
// data/live.ts builds the same view models from the API, and every action goes through post() below.
import { createContext, useContext } from "react";
import type { Pack } from "./types";
import demo from "../demo/demo.json";

export type Mode = "live" | "demo";

export interface Lab {
  mode: Mode;
  /** True when no umbra serve answered: the static site. */
  offline: boolean;
  pack: Pack;
  setPack: (f: (p: Pack) => Pack) => void;
  /** Reload the parts of the pack that come from the API (model, runs, reports). */
  refresh: () => Promise<void>;
  error: string | null;
  setError: (e: string | null) => void;
}

export const demoPack = demo as unknown as Pack;

export const LabContext = createContext<Lab | null>(null);

export function useLab(): Lab {
  const v = useContext(LabContext);
  if (!v) throw new Error("useLab outside LabContext");
  return v;
}

export interface Health {
  mode: Mode;
  version?: string;
  runs_dir?: string;
  vram_budget_mib?: number;
  running_jobs?: number;
}

export async function health(): Promise<Health | null> {
  try {
    const r = await fetch("/api/health", { headers: { Accept: "application/json" } });
    if (!r.ok) return null;
    const j = await r.json();
    return j && (j.mode === "live" || j.mode === "demo") ? (j as Health) : null;
  } catch {
    return null;
  }
}

export async function get<T = unknown>(path: string): Promise<T> {
  const r = await fetch(path, { headers: { Accept: "application/json" } });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error((j && (j as { error?: string }).error) || r.status + " " + r.statusText);
  return j as T;
}

interface Job {
  id: string;
  status: string;
  error: string | null;
  result: unknown;
  progress: unknown;
}

/** POST with a JSON body (the server refuses anything else). A 202 is a job: wait for it and return its result. */
export async function post<T = unknown>(path: string, body: Record<string, unknown>, onProgress?: (p: unknown) => void): Promise<T> {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json", Accept: "application/json" }, body: JSON.stringify(body) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error((j && (j as { error?: string }).error) || r.status + " " + r.statusText);
  if (r.status !== 202) return j as T;
  let job = j as Job;
  for (let wait = 250; ; wait = Math.min(wait * 1.5, 2000)) {
    if (job.status === "done") return job.result as T;
    if (job.status === "failed" || job.status === "cancelled") throw new Error(job.error || "job " + job.status);
    onProgress?.(job.progress);
    await new Promise((res) => setTimeout(res, wait));
    job = await get<Job>("/api/jobs/" + job.id);
  }
}

/** Demo or live: ?demo=1 and ?tour=1 open the tour (umbra demo opens /?demo=1). */
export function wantsTour(): boolean {
  const q = new URLSearchParams(window.location.search);
  return q.has("demo") || q.has("tour");
}
