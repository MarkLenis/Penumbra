// The app's state (which screen, run, place and tab), kept in the URL hash so every view has a link, and the context
// that hands it and the workspace to every screen.

import { createContext, useContext } from "react";
import type { Workspace } from "./data";
import type { MaskMethod, Place, Run, Screen, Tab } from "./model";

export type Modal = null | "palette" | "import" | "new";

export interface AppState {
  screen: Screen;
  run: string;
  place: number;
  tab: Tab;
  /** The edge of the chain the message screen shows. */
  edge: number;
  /** The reader picked on the audit graph. */
  auditReader: string;
  /** The reader picked on the Readers screen. */
  reader: string;
  /** The report picked on the Reports screen ("<run>/<name>"). */
  report: string;
  mask: MaskMethod;
  pair: string;
  /** The address of umbra serve. */
  api: string;
  /** "auto": the service when it answers; "record": the recorded runs. */
  src: "auto" | "record";
}

export const DEFAULTS: AppState = {
  screen: "run",
  run: "",
  place: 0,
  tab: "Audit",
  edge: 0,
  auditReader: "Trained reader",
  reader: "Difference of means",
  report: "",
  mask: "erase",
  pair: "M",
  api: "http://127.0.0.1:8765",
  src: "auto",
};

const KEYS = Object.keys(DEFAULTS) as (keyof AppState)[];

export function readHash(): AppState {
  const p = new URLSearchParams(location.hash.replace(/^#/, ""));
  const st = { ...DEFAULTS } as Record<string, unknown>;
  for (const k of KEYS) {
    const v = p.get(k);
    if (v === null) continue;
    st[k] = typeof DEFAULTS[k] === "number" ? Number(v) || 0 : v;
  }
  return st as unknown as AppState;
}

export function writeHash(st: AppState) {
  const p = new URLSearchParams();
  for (const k of KEYS) if (st[k] !== DEFAULTS[k]) p.set(k, String(st[k]));
  const h = p.toString();
  history.replaceState(null, "", h ? `#${h}` : location.pathname + location.search);
}

export interface App {
  st: AppState;
  set: (patch: Partial<AppState>) => void;
  ws: Workspace;
  /** The current run and place (the first run when none is picked). */
  run: Run | undefined;
  place: Place | undefined;
  modal: Modal;
  setModal: (m: Modal) => void;
  /** Open a run (and a place and a tab) in the chain. */
  openRun: (run: string, place?: number, tab?: Tab) => void;
}

export const AppContext = createContext<App | null>(null);

export function useApp(): App {
  const a = useContext(AppContext);
  if (!a) throw new Error("useApp outside the Umbra app");
  return a;
}

/** The command line of a check, as the CLI takes it. */
export function command(check: string, run: string, extra = "") {
  return `umbra ${check} runs/${run}${extra ? " " + extra : ""}`;
}
