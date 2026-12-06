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

// The demo's lie story, recorded the same way (demo/record_spec_lie.json): the Liar example with its tracked token,
// the probe's shading, the "Make it answer falsely" grid and the Mafia line. Optional: the build works without it.
const stories = import.meta.glob("../demo/lie_story.json", { eager: true, import: "default" }) as Record<string, unknown>;
export const storyPack: Pack | null = (Object.values(stories)[0] as Pack | undefined) ?? null;

/** ?demo=lie (or ?story) opens the recorded lie story instead of the tour's pack. */
export function wantsStory(): boolean {
  const q = new URLSearchParams(window.location.search);
  return q.get("demo") === "lie" || q.has("story");
}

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
  return (q.has("demo") && q.get("demo") !== "lie") || q.has("tour");
}
