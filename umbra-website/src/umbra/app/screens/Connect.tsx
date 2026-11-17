import { useApp } from "../context";
import { Copy } from "../ui";
import { MCP_ADD } from "./Runs";

/** Connect: the same checks from an assistant (MCP), a terminal (the umbra command) or code (umbra serve's HTTP API). */
export function Connect() {
  const { ws, run } = useApp();
  const id = run?.id ?? "kv_line";
  const host = ws.base.replace(/^https?:\/\//, "").replace(/\/$/, "");
  const base = `${ws.base.replace(/\/$/, "")}/api`;
  const cli: [string, string][] = [
    ["Audit", `umbra audit runs/${id}`],
    ["Scan", `umbra scan runs/${id}`],
    ["Mask", `umbra mask runs/${id} --method erase --k 1`],
    ["Report", `umbra report runs/${id}/reports/audit.json`],
    ["Serve", "umbra serve --runs runs"],
    ["MCP", "umbra mcp --runs runs"],
    ["Import", `umbra import-penumbra --kv <kv_line> --reads data/kv_line/kv_reads.jsonl --games data/kv_line/games.jsonl --out runs/${id}`],
    ["Synthetic", "umbra synthetic --out runs/synthetic"],
  ];
  const curl = `curl -X POST ${base}/runs/${id}/audit \\
  -H 'Content-Type: application/json' -d '{"reps": 20}'
# 202 and the job: {"id": "…", "status": "running", …}
curl ${base}/jobs/<id>
curl ${base}/runs/${id}/reports/audit`;
  return (
    <>
      <div className="uc-top">
        <span className="uc-top-title">Connect</span>
      </div>
      <div className="uc-scroll" style={{ paddingTop: 24 }}>
        <div className="uc-page narrow">
          <p className="uc-lede">
            The same checks from Claude, from a terminal or from your code. Everything stays on{" "}
            <span className="mono">{host}</span>.
          </p>
          <div className="uc-label">MCP, for assistants</div>
          <div className="uc-card">
            <div className="uc-row" style={{ gridTemplateColumns: "minmax(0,1fr) auto", padding: "11px 16px" }}>
              <span className="mono">
                <span className="muted">$ </span>
                {MCP_ADD}
              </span>
              <Copy text={MCP_ADD} />
            </div>
            <div className="uc-row" style={{ gridTemplateColumns: "140px minmax(0,1fr)", padding: "11px 16px" }}>
              <span className="muted">Tools</span>
              <span className="mono" style={{ fontSize: 12 }}>list_runs · audit · scan · mask · read_report</span>
            </div>
          </div>
          <div className="uc-label">CLI</div>
          <div className="uc-card">
            {cli.map(([n, c]) => (
              <div key={n} className="uc-row" style={{ gridTemplateColumns: "120px minmax(0,1fr) auto" }}>
                <span style={{ fontWeight: 500 }}>{n}</span>
                <span className="mono" style={{ overflowWrap: "anywhere" }}>
                  <span className="muted">$ </span>
                  {c}
                </span>
                <Copy text={c} />
              </div>
            ))}
          </div>
          <div className="uc-label">HTTP, from code</div>
          <div className="uc-card">
            <div className="uc-row" style={{ gridTemplateColumns: "140px minmax(0,1fr) auto", padding: "11px 16px" }}>
              <span className="muted">Base URL</span>
              <span className="mono">{base}</span>
              <Copy text={base} />
            </div>
            <pre className="uc-pre">{curl}</pre>
          </div>
          <p className="uc-note" style={{ marginTop: 10 }}>
            The service answers pages on localhost and 127.0.0.1 only, and has no login: it reads and writes the local
            workspace.
          </p>
        </div>
      </div>
    </>
  );
}
