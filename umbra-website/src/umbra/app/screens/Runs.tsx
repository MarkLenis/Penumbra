import { command, useApp } from "../context";
import type { Run } from "../model";
import { Btn, Copy, Glyph, STATUS_SHORT, f3, statusColor } from "../ui";

export const MCP_ADD = "claude mcp add umbra -- umbra mcp --runs runs";

/** A run's places in a row, joined by arrows, on the dotted board. */
export function MiniChain({ run }: { run: Run }) {
  return (
    <div className="uc-mini">
      {run.places.map((p, i) => (
        <span key={p.id} style={{ display: "contents" }}>
          {i > 0 && <span className="uc-arrow" />}
          <span className="uc-mini-place">
            <Glyph s={p.s} />
            <span>{p.name}</span>
            <span style={{ color: statusColor(p.s) }}>{STATUS_SHORT[p.s]}</span>
            <span className="mono">{p.v === null ? "" : f3(p.v)}</span>
          </span>
        </span>
      ))}
    </div>
  );
}

export function RunRow({ run, dense = false }: { run: Run; dense?: boolean }) {
  const { openRun } = useApp();
  const n = run.reports.length;
  return (
    <button type="button" className="uc-runrow" style={dense ? { padding: "12px 16px" } : undefined} onClick={() => openRun(run.id, 0, "Audit")}>
      <div>
        <div className="mono" style={{ fontSize: 14 }}>{run.id}</div>
        <div className="muted" style={{ fontSize: 13 }}>
          {run.desc}
          {run.messages !== null && (
            <>
              , <span className="mono">{run.messages}</span> messages
            </>
          )}
        </div>
      </div>
      <MiniChain run={run} />
      <div className="muted" style={{ textAlign: "right", fontSize: 13 }}>
        {n} report{n === 1 ? "" : "s"}
        <div style={{ fontSize: 12 }}>{run.source === "live" ? "on the service" : "recorded"}</div>
      </div>
    </button>
  );
}

/** Runs: the recorded agent messages of the workspace, each as a chain of places. */
export function Runs() {
  const { ws, setModal } = useApp();
  const live = ws.source === "live";
  const first = ws.runs[0]?.id ?? "kv_line";
  return (
    <>
      <div className="uc-top">
        <span className="uc-top-title">Runs</span>
        <span className="mono muted" style={{ fontSize: 13 }}>
          {live ? "workspace of umbra serve" : "recorded runs in public/data/umbra"}
        </span>
        <div className="uc-actions">
          <Btn onClick={() => setModal("import")}>Import</Btn>
          <Btn solid onClick={() => setModal("new")}>
            New check
          </Btn>
        </div>
      </div>
      <div className="uc-scroll" style={{ paddingTop: 24 }}>
        <div className="uc-page">
          <p className="uc-lede" style={{ marginBottom: 20 }}>
            {live ? (
              <>Recorded agent messages in the workspace of <span className="mono">umbra serve</span>.</>
            ) : (
              <>
                Recorded agent messages of Penumbra's pilots. Start <span className="mono">umbra serve --runs runs</span> for your own.
              </>
            )}{" "}
            Each run is a chain of places; open one to check what readers can read from it.
          </p>
          <div className="uc-dashed" style={{ margin: "-4px 0 20px" }}>
            <span>Import tensors recorded with llama.cpp.</span>
            <span className="muted">The AVP format comes later.</span>
            <span className="ml-auto">
              <Btn onClick={() => setModal("import")}>Import</Btn>
            </span>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            {ws.runs.map((r) => (
              <RunRow key={r.id} run={r} />
            ))}
            {!ws.runs.length && <p className="uc-lede">{ws.ready ? "The workspace has no runs." : "Reading the runs…"}</p>}
          </div>
          <div className="uc-label" style={{ marginTop: 40 }}>Same checks elsewhere</div>
          {[
            ["Terminal", command("audit", first)],
            ["Assistant, over MCP", MCP_ADD],
          ].map(([k, c], i) => (
            <div
              key={k}
              className="uc-row"
              style={{
                gridTemplateColumns: "180px minmax(0,1fr) auto",
                gap: 24,
                padding: "10px 0",
                borderTop: "1px solid var(--line)",
                borderBottom: i === 1 ? "1px solid var(--line)" : undefined,
              }}
            >
              <span className="muted">{k}</span>
              <span className="mono">
                <span className="muted">$ </span>
                {c}
              </span>
              <Copy text={c} plain />
            </div>
          ))}
        </div>
      </div>
    </>
  );
}
