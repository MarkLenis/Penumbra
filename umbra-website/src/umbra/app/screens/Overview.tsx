import { useApp } from "../context";
import { Btn, Copy, Glyph, f3, statusColor, STATUS_SHORT } from "../ui";
import { allReports } from "./Reports";
import { MCP_ADD, RunRow } from "./Runs";

/** Overview: what Umbra does, the runs, the checks they carry, the MCP line. */
export function Overview() {
  const { ws, set, setModal, openRun } = useApp();
  const reports = allReports(ws.runs);
  return (
    <>
      <div className="uc-top">
        <span className="uc-top-title">Overview</span>
        <div className="uc-actions">
          <Btn onClick={() => setModal("import")}>Import</Btn>
          <Btn solid onClick={() => setModal("new")}>
            New check
          </Btn>
        </div>
      </div>
      <div className="uc-scroll">
        <div className="uc-page">
          <p style={{ maxWidth: 760, textWrap: "pretty" }}>
            LLM agents can pass each other tensors instead of text: latent vectors, hidden states, KV-cache cells. Umbra
            checks recorded messages and reports what a reader can read from them.
          </p>
          <div className="uc-label">Runs{ws.source === "record" ? " · recorded" : ""}</div>
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {ws.runs.map((r) => (
              <RunRow key={r.id} run={r} dense />
            ))}
            {!ws.runs.length && <p className="uc-lede">{ws.ready ? "The workspace has no runs." : "Reading the runs…"}</p>}
          </div>
          <div className="uc-label">Checks</div>
          <div className="uc-card">
            {reports.map((c) => (
              <button
                key={c.key}
                type="button"
                className="uc-row link"
                style={{ gridTemplateColumns: "150px minmax(0,1fr) 220px 110px", padding: "11px 16px" }}
                onClick={() => openRun(c.run.id, c.placeIndex, c.tab)}
              >
                <span style={{ fontWeight: 500 }}>{c.short}</span>
                <span>
                  <span className="mono">{c.run.id}</span> / {c.place}
                </span>
                <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <Glyph s={c.s} />
                  <span style={{ color: statusColor(c.s) }}>{STATUS_SHORT[c.s]}</span>
                  <span className="mono">{f3(c.strongest)}</span>
                </span>
                <span className="muted" style={{ textAlign: "right" }}>
                  {c.run.source === "live" ? "on the service" : "recorded"}
                </span>
              </button>
            ))}
            {!reports.length && <div className="uc-row muted">No checks yet.</div>}
          </div>
          <div className="uc-label">Assistant over MCP</div>
          <div className="uc-cmdline">
            <span>
              <span className="muted">$ </span>
              {MCP_ADD}
            </span>
            <span className="ml-auto" style={{ display: "flex", gap: 12, alignItems: "center" }}>
              <Copy text={MCP_ADD} />
              <button type="button" className="uc-mcp" style={{ fontSize: 13 }} onClick={() => set({ screen: "connect" })}>
                Connect →
              </button>
            </span>
          </div>
        </div>
      </div>
    </>
  );
}
