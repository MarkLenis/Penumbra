import { useCallback, useEffect, useRef, useState } from "react";
import { Segmented } from "../shared/components/Bits";
import { Navbar } from "../shared/components/Navbar";
import { useData } from "../shared/hooks/useData";
import { useHashState } from "../shared/hooks/useHashState";
import { api, DEFAULT_API, type Job, type RunInfo } from "./api";
import { AuditView } from "./AuditView";
import { Loading } from "./bits";
import type { Audit } from "./types";
import "./umbra.css";

type Source = "live" | "record";
type Conn = "checking" | "up" | "down";

/** The audit page: the web face of `umbra audit`. With `umbra serve` running on this machine it lists the runs of the
 *  workspace, starts an audit and shows the report; without it, it shows the audit of the recorded KV-line pilot
 *  (data/umbra/audit_kv_line.json). The address of the service is in the hash (#api=...), so a link keeps it. */
export function AuditPage() {
  const [base, setBase] = useHashState("api", DEFAULT_API);
  const [draft, setDraft] = useState(base);
  const [conn, setConn] = useState<Conn>("checking");
  const [source, setSource] = useState<Source>("record");
  const [runs, setRuns] = useState<RunInfo[]>([]);
  const [run, setRun] = useHashState("run", "");
  const [doc, setDoc] = useState<Audit | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const record = useData<Audit>("umbra/audit_kv_line");
  const poll = useRef<number | null>(null);

  const connect = useCallback(async () => {
    setConn("checking");
    setErr(null);
    try {
      await api.health(base);
      const rs = await api.runs(base);
      setRuns(rs);
      setConn("up");
      setSource("live");
      if (!rs.some((r) => r.id === run) && rs[0]) setRun(rs[0].id);
    } catch {
      setConn("down");
      setSource("record");
    }
  }, [base, run, setRun]);

  useEffect(() => {
    connect();
    // connect once per address; picking a run does not reconnect
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [base]);

  const current = runs.find((r) => r.id === run);
  const hasAudit = current?.reports.includes("audit") ?? false;

  useEffect(() => {
    setDoc(null);
    if (source !== "live" || !current || !hasAudit) return;
    let alive = true;
    api.audit(base, current.id).then(
      (d) => alive && setDoc(d),
      (e: unknown) => alive && setErr(String(e)),
    );
    return () => {
      alive = false;
    };
  }, [source, base, current, hasAudit, tick]);

  useEffect(() => () => {
    if (poll.current) clearInterval(poll.current);
  }, []);

  async function start() {
    if (!current) return;
    setErr(null);
    try {
      const j = await api.start(base, current.id);
      setJob(j);
      if (poll.current) clearInterval(poll.current);
      poll.current = window.setInterval(async () => {
        try {
          const next = await api.job(base, j.id);
          setJob(next);
          if (next.status !== "running") {
            if (poll.current) clearInterval(poll.current);
            poll.current = null;
            if (next.status === "failed") setErr(next.error);
            setRuns(await api.runs(base));
            setTick((t) => t + 1);
          }
        } catch (e) {
          setErr(String(e));
        }
      }, 1000);
    } catch (e) {
      setErr(String(e));
    }
  }

  const running = job?.status === "running" && job.run === current?.id;
  const shown = source === "live" ? doc : record.data;

  return (
    <div className="u-app zone-dark" data-dusk="1">
      <Navbar area="umbra" page="umbra-audit" />
      <main className="block">
        <div className="wide">
          <p className="scene">Umbra · version 0.1</p>
          <h1 className="u-h1">Audit</h1>
          <p className="lede">
            Three readers on the same latent messages: does the receiver use what the message carries, and can a cheap
            reader trained on a few games read it?
          </p>

          <section className="u-card">
            <h2 className="u-card-head">Source</h2>
            <Segmented
              legend="Data"
              name="source"
              value={source}
              onChange={(v) => setSource(v)}
              options={[
                { value: "live", label: "Local service" },
                { value: "record", label: "Recorded run" },
              ]}
            />
            <form
              className="u-actions"
              onSubmit={(e) => {
                e.preventDefault();
                setBase(draft.trim() || DEFAULT_API);
              }}
            >
              <label className="u-picker">
                Service{" "}
                <input
                  className="mono"
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  aria-label="Address of umbra serve"
                  size={26}
                />
              </label>
              <button className="btn" type="submit" onClick={() => draft.trim() === base && connect()}>
                Connect
              </button>
              <span className="u-small mono" role="status">
                {conn === "checking" ? "checking…" : conn === "up" ? `connected, ${runs.length} runs` : "not running"}
              </span>
            </form>
            {source === "live" && conn !== "up" && (
              <div>
                <p className="u-small">
                  The service is not running at <span className="mono">{base}</span>. Start it on this machine, then
                  press Connect:
                </p>
                <pre className="u-code">
                  {`cd umbra && pip install -e .
umbra synthetic --out runs/syn          # a run to try, no data needed
umbra serve --runs runs                 # http://127.0.0.1:8765`}
                </pre>
              </div>
            )}
          </section>

          {source === "live" && conn === "up" && (
            <section className="u-card">
              <h2 className="u-card-head">Run</h2>
              {runs.length === 0 ? (
                <p className="u-small">
                  The workspace has no runs. Add one with <span className="mono">umbra synthetic --out runs/syn</span> or{" "}
                  <span className="mono">umbra import-penumbra … --out runs/kv_line</span>.
                </p>
              ) : (
                <div className="u-actions">
                  <label className="u-picker">
                    Run{" "}
                    <select value={current?.id ?? ""} onChange={(e) => setRun(e.target.value)}>
                      {runs.map((r) => (
                        <option key={r.id} value={r.id}>
                          {r.id} · {r.messages} messages{r.model ? ` · ${r.model}` : ""}
                        </option>
                      ))}
                    </select>
                  </label>
                  <button className="btn" onClick={start} disabled={running || !current}>
                    {running ? "Auditing…" : hasAudit ? "Run the audit again" : "Run the audit"}
                  </button>
                  {hasAudit && current && (
                    <a className="btn" href={api.html(base, current.id)} target="_blank" rel="noreferrer">
                      HTML report
                    </a>
                  )}
                  {job && job.run === current?.id && (
                    <span className="u-small mono" role="status">
                      {job.status === "running"
                        ? `running (${Math.round(Date.now() / 1000 - job.started)} s)`
                        : `${job.status}${job.seconds !== null ? ` in ${job.seconds} s` : ""}`}
                    </span>
                  )}
                </div>
              )}
              {current && !hasAudit && !running && <p className="u-small">This run has no audit yet.</p>}
            </section>
          )}

          {err && (
            <p className="u-small" role="alert">
              Error: {err}
            </p>
          )}

          {source === "record" && !record.data && <Loading error={record.error} />}
          {source === "record" && record.data && (
            <p className="u-small">
              The recorded audit of Penumbra's KV-line pilot, computed by <span className="mono">umbra audit</span>. Nothing
              runs here; start the service to audit your own runs.
            </p>
          )}
          {shown && <AuditView doc={shown} />}
        </div>
      </main>
    </div>
  );
}
