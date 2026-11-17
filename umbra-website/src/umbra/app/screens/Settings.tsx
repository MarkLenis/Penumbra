import { useEffect, useState, type ReactNode } from "react";
import { useApp } from "../context";
import { Btn, Later, Seg } from "../ui";

function Kv({ k, children, action }: { k: ReactNode; children: ReactNode; action?: ReactNode }) {
  return (
    <div className="uc-row uc-kv">
      <span className="muted">{k}</span>
      <span>{children}</span>
      {action ?? <span />}
    </div>
  );
}

/** Settings: the service this page talks to, and what the checks run with. */
export function Settings() {
  const { st, set, ws, run } = useApp();
  const [draft, setDraft] = useState(st.api);
  useEffect(() => setDraft(st.api), [st.api]);
  const connect = () => {
    const v = draft.trim() || "http://127.0.0.1:8765";
    if (v === st.api) ws.reload();
    else set({ api: v });
  };
  const status =
    ws.conn === "checking"
      ? "checking…"
      : ws.conn === "up"
        ? `umbra serve ${ws.version ?? ""} answers${ws.source === "record" ? ", recorded runs shown" : `, ${ws.runs.length} runs`}`
        : "not running: the page shows the recorded runs";
  const model = run?.audit?.model ?? run?.model;
  return (
    <>
      <div className="uc-top">
        <span className="uc-top-title">Settings</span>
      </div>
      <div className="uc-scroll" style={{ paddingTop: 0 }}>
        <div className="uc-page narrow">
          <div className="uc-label">Service</div>
          <div className="uc-card">
            <form
              className="uc-row uc-kv"
              onSubmit={(e) => {
                e.preventDefault();
                connect();
              }}
            >
              <span className="muted">Address</span>
              <input className="uc-input" value={draft} onChange={(e) => setDraft(e.target.value)} aria-label="Address of umbra serve" />
              <Btn sm solid onClick={connect}>
                Connect
              </Btn>
            </form>
            <Kv k="Status">
              <span className={ws.conn === "up" ? "" : "muted"}>{status}</span>
            </Kv>
            <Kv k="Show">
              <Seg
                label="Source"
                value={st.src}
                onChange={(v) => set({ src: v })}
                items={[
                  { value: "auto", label: "Local service when it answers" },
                  { value: "record", label: "Recorded runs" },
                ]}
              />
            </Kv>
            {ws.conn !== "up" && (
              <pre className="uc-pre">{`cd umbra && pip install -e .
umbra synthetic --out runs/synthetic      # a run to try, no data needed
umbra serve --runs runs                   # http://127.0.0.1:8765`}</pre>
            )}
          </div>
          <div className="uc-label">Model</div>
          <div className="uc-card">
            <Kv k="Model of this run" action={<Later>Change</Later>}>
              <span className="mono">{model || "—"}</span>
            </Kv>
            <Kv k="Runtime">llama.cpp</Kv>
            <Kv k="Needs">open weights and the states the model computed</Kv>
          </div>
          <div className="uc-label">GPU</div>
          <div className="uc-card">
            <Kv k="Device" action={<Later>Change</Later>}>
              auto
            </Kv>
            <Kv k="Readers">on CPU; the trained reader needs no GPU</Kv>
          </div>
          <div className="uc-label">Folders</div>
          <div className="uc-card">
            <Kv k="Runs">
              {ws.source === "live" ? (
                <>the workspace of umbra serve (<span className="mono">--runs</span>)</>
              ) : (
                <span className="mono">public/data/umbra/</span>
              )}
            </Kv>
            <Kv k="Reports">
              <span className="mono">&lt;run&gt;/reports/</span>
            </Kv>
          </div>
          <div className="uc-label">Defaults</div>
          <div className="uc-card">
            <Kv k="Interval">
              <span className="mono">95%</span>
            </Kv>
            <Kv k="Export format">JSON and HTML</Kv>
          </div>
        </div>
      </div>
    </>
  );
}
