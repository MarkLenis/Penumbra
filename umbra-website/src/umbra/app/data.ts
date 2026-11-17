// Where the app's runs come from. With `umbra serve` running on this machine (default http://127.0.0.1:8765) the
// runs and reports of its workspace, and checks start there as background jobs. Without it, the recorded runs in
// public/data/umbra/: the KV-line pilot (kv_line.json and certificates.json, written by `umbra demo`), the KV relay
// (kv_relay.json) and the 32B pilot's L-16 soft cell (latent_16.json, copied by hand from Penumbra's reports).

import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Check, type Job, type RunInfo } from "../api";
import type { Audit, CanaryReport, Certificate, Certificates, DecodeReport, KvLine, KvRelay, RelayReport, SealReport } from "../types";
import { withReports, runFromAudit, runFromLatent, runFromRelay, scanFromKvLine, scanFromReport, type Latent16, type Run, type Source } from "./model";

export type Conn = "checking" | "up" | "down";

async function file<T>(name: string): Promise<T> {
  const r = await fetch(`${import.meta.env.BASE_URL}data/umbra/${name}.json`);
  if (!r.ok) throw new Error(`${name}.json: ${r.status}`);
  return r.json() as Promise<T>;
}

export async function loadRecord(): Promise<Run[]> {
  const [kv, certs, relay, latent] = await Promise.all([
    file<KvLine>("kv_line"),
    file<Certificates>("certificates"),
    file<KvRelay>("kv_relay"),
    file<Latent16>("latent_16"),
  ]);
  const mine = Object.fromEntries(Object.entries(certs.certificates).filter(([, c]) => c.run === kv.run));
  const kvRun = runFromAudit(
    {
      id: kv.run,
      source: "record",
      messages: kv.audit.messages,
      games: kv.info.games,
      model: kv.info.model,
      kind: kv.info.kind,
      stamp: kv.stamp,
      pairs: Object.keys(kv.info.pairs),
      reports: ["audit", "scan", ...Object.keys(mine)],
    },
    kv.audit,
    scanFromKvLine(kv),
    mine,
  );
  return [kvRun, runFromRelay(relay), runFromLatent(latent)];
}

async function loadLiveRun(base: string, info: RunInfo): Promise<Run> {
  const has = (n: string) => info.reports.includes(n);
  const get = <T,>(n: string) => (has(n) ? api.report<T>(base, info.id, n).catch(() => undefined) : Promise.resolve(undefined));
  const certNames = info.reports.filter((r) => r.startsWith("certificate_"));
  const [audit, scan, decode, relay, canary, seal, verify, ...certs] = await Promise.all([
    get<Audit>("audit"),
    get<Parameters<typeof scanFromReport>[0]>("scan"),
    get<DecodeReport>("decode"),
    get<RelayReport>("relay"),
    get<CanaryReport>("canary"),
    get<SealReport>("seal"),
    get<SealReport>("verify"),
    ...certNames.map((n) => get<Certificate>(n)),
  ]);
  const certMap: Record<string, Certificate> = {};
  certNames.forEach((n, i) => {
    const c = certs[i];
    if (c) certMap[n] = c;
  });
  const run = runFromAudit(
    { id: info.id, source: "live", messages: info.messages, games: info.games, model: info.model, kind: info.kind, stamp: info.stamp, pairs: info.pairs, reports: info.reports },
    audit,
    scan ? scanFromReport(scan) : undefined,
    certMap,
  );
  return withReports(run, { decode, relayLive: relay, canary, seal, verify, channel: info.channel });
}

export async function loadLive(base: string): Promise<Run[]> {
  const infos = await api.runs(base);
  return Promise.all(infos.map((i) => loadLiveRun(base, i)));
}

export interface Workspace {
  source: Source;
  conn: Conn;
  base: string;
  version: string | null;
  runs: Run[];
  ready: boolean;
  error: string | null;
  jobs: Job[];
  /** Check the service again and reload its runs. */
  reload: () => void;
  /** Start a check on the service; resolves when the job is done (or failed). */
  start: (run: string, check: Check, args?: Record<string, string | number>) => Promise<Job | null>;
  /** Import the latent batches of a Penumbra log into the service's workspace; resolves with the finished job. */
  importLatent: (args: { log: string; latents: string; batch?: string }) => Promise<Job | null>;
  running: (run: string, check: string) => Job | undefined;
}

/** `want` "auto" uses the service when it answers; "record" always shows the recorded runs. */
export function useWorkspace(base: string, want: "auto" | "record"): Workspace {
  const [conn, setConn] = useState<Conn>("checking");
  const [version, setVersion] = useState<string | null>(null);
  const [live, setLive] = useState<Run[] | null>(null);
  const [record, setRecord] = useState<Run[] | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const timers = useRef<number[]>([]);

  useEffect(() => {
    loadRecord().then(setRecord, (e: unknown) => setError(`Could not read the recorded runs: ${String(e)}`));
  }, []);

  useEffect(() => {
    let alive = true;
    setConn((c) => (c === "up" ? c : "checking"));
    (async () => {
      try {
        const h = await api.health(base);
        if (!alive) return;
        setVersion(h.version);
        const runs = await loadLive(base);
        if (!alive) return;
        setLive(runs);
        setConn("up");
      } catch {
        if (alive) {
          setConn("down");
          setLive(null);
        }
      }
    })();
    return () => {
      alive = false;
    };
  }, [base, tick]);

  // The service may start after the page (or restart): while it is down, ask it quietly and connect once it answers.
  useEffect(() => {
    if (conn !== "down" || want === "record") return;
    const t = window.setInterval(() => {
      api.health(base).then(() => setTick((k) => k + 1), () => undefined);
    }, 4000);
    return () => clearInterval(t);
  }, [conn, base, want]);

  useEffect(
    () => () => {
      timers.current.forEach((t) => clearInterval(t));
    },
    [],
  );

  const reload = useCallback(() => setTick((t) => t + 1), []);

  /** Poll a job every 0.5 s until it is done or failed; then read that run's reports again (all runs after an
   * import) before the job shows as finished, so the button stays busy until the result is on the screen. */
  const follow = useCallback(
    (j: Job, what: string) =>
      new Promise<Job | null>((resolve) => {
        setJobs((js) => [j, ...js.filter((x) => x.id !== j.id)]);
        let busy = false;
        const t = window.setInterval(async () => {
          if (busy) return;
          busy = true;
          try {
            const next = await api.job(base, j.id);
            if (next.status === "running") {
              busy = false;
              return;
            }
            clearInterval(t);
            if (next.status === "failed") setError(`${what} failed: ${next.error}`);
            const info = j.run !== "*" ? (await api.runs(base)).find((i) => i.id === j.run) : undefined;
            if (info) {
              const fresh = await loadLiveRun(base, info);
              setLive((ls) => (ls ? ls.map((x) => (x.id === fresh.id ? fresh : x)) : ls));
            } else setTick((k) => k + 1);
            setJobs((js) => js.map((x) => (x.id === next.id ? next : x)));
            resolve(next);
          } catch (e) {
            clearInterval(t);
            setError(`${what}: ${e instanceof Error ? e.message : String(e)}`);
            setJobs((js) => js.map((x) => (x.id === j.id ? { ...x, status: "failed", error: String(e) } : x)));
            resolve(null);
          }
        }, 500);
        timers.current.push(t);
      }),
    [base],
  );

  const start = useCallback(
    async (run: string, check: Check, args: Record<string, string | number> = {}) => {
      setError(null);
      try {
        return await follow(await api.check(base, run, check, args), `${check} on ${run}`);
      } catch (e) {
        setError(`Could not start ${check}: ${e instanceof Error ? e.message : String(e)}`);
        return null;
      }
    },
    [base, follow],
  );

  const importLatent = useCallback(
    async (args: { log: string; latents: string; batch?: string }) => {
      setError(null);
      try {
        return await follow(await api.importLatent(base, args), "import");
      } catch (e) {
        setError(`Could not import: ${e instanceof Error ? e.message : String(e)}`);
        return null;
      }
    },
    [base, follow],
  );

  const running = useCallback(
    (run: string, check: string) => jobs.find((j) => j.status === "running" && j.run === run && j.check === check),
    [jobs],
  );

  const source: Source = want === "record" || conn !== "up" ? "record" : "live";
  // The KV relay has no importer yet (its cells are not on this machine): live mode shows its recorded report next to
  // the workspace's runs, marked as a record.
  const relays = (record ?? []).filter((r) => r.kind === "relay" && !(live ?? []).some((l) => l.id === r.id));
  const runs = (source === "live" ? (live ? [...live, ...relays] : null) : record) ?? [];
  const ready = source === "live" ? live !== null : record !== null;
  return { source, conn, base, version, runs, ready, error, jobs, reload, start, importLatent, running };
}
