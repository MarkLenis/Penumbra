// Reports, Settings & MCP: one nav item, three tabs. After ScreenReports of round 4: every measurement as a static page
// (list span 8, the picked report span 4), where Umbra keeps its files on this machine, and how to give an agent the
// same tools over MCP.
import { useState } from "react";
import type { Report } from "../data/types";
import { useLab } from "../data/source";
import { firstSentence } from "../data/derive";
import { Page } from "../ui/bits";
import { useShell } from "../ui/shell";
import type { ScreenId } from "../ui/shell";
import { Empty, Spec } from "./common";

type Tab = "reports" | "settings" | "connect";

const HEAD: Record<Tab, [string, string]> = {
  reports: ["Reports", "Every measurement as a static page you can share, diff or attach to an issue."],
  settings: ["Settings", "Where Umbra keeps runs, reports and caches on this machine."],
  connect: ["Connect an agent", "Give Claude Code or Cursor the same tools as this interface."],
};

const TYPES = ["all", "probe", "compare", "direction", "steer", "contrast", "doctor"] as const;
type Filter = (typeof TYPES)[number];

/** The 14 tools of `umbra mcp` (umbra/src/umbra/serve/mcp.py), in its order. */
export const MCP_TOOLS: [string, string][] = [
  ["list_runs", "Runs, labels and points"],
  ["doctor", "Six checks and the noise floor"],
  ["capture", "Activations from a GGUF"],
  ["import", "Arrays from .npz or .safetensors"],
  ["probe", "Readers by layer with controls"],
  ["score", "Out-of-fold score per record"],
  ["erase", "LEACE or DiffMeans, then re-read"],
  ["compare", "Two runs, layer by layer"],
  ["direction", "Extract and export .cvec.gguf"],
  ["steer", "Apply a direction, measure side effects"],
  ["lens", "Logit lens for one token"],
  ["kv_summary", "K and V norms, sinks, cache size"],
  ["contrast", "Context A vs B, KV transplant"],
  ["read_report", "Read a report back as JSON"],
];

export function Reports({ tab, onTab }: { tab: Tab; onTab: (t: ScreenId) => void }) {
  const [title, question] = HEAD[tab];
  const [f, setF] = useState<Filter>("all");
  const bar = (
    <>
    <div className="ul-sels">
      <div className="ul-seg" role="tablist" aria-label="Reports, Settings, Connect">
        {(["reports", "settings", "connect"] as Tab[]).map((t) => (
          <button key={t} role="tab" aria-selected={t === tab} aria-pressed={t === tab} onClick={() => onTab(t)}>
            {HEAD[t][0] === "Connect an agent" ? "Connect" : HEAD[t][0]}
          </button>
        ))}
      </div>
    </div>
    {tab === "reports" ? (
      <div className="ul-acts">
        <div className="ul-utabs" role="tablist" aria-label="Report type">
          {TYPES.map((t) => (
            <button key={t} role="tab" aria-selected={t === f} onClick={() => setF(t)}>
              {t}
            </button>
          ))}
        </div>
      </div>
    ) : null}
    </>
  );
  return (
    <Page title={title} question={question} bar={bar}>
      {tab === "reports" ? <ReportList f={f} /> : null}
      {tab === "settings" ? <Settings /> : null}
      {tab === "connect" ? <Connect /> : null}
    </Page>
  );
}

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

function copy(text: string) {
  void navigator.clipboard?.writeText(text).catch(() => undefined);
}

function ReportList({ f }: { f: Filter }) {
  const lab = useLab();
  const sh = useShell();
  const reports = lab.pack.reports;
  const [pick, setPick] = useState<Report | null>(reports[0] ?? null);
  const list = reports.filter((r) => f === "all" || r.type === f);
  const sel = pick && reports.includes(pick) ? pick : (list[0] ?? null);
  const cols = sh.narrow ? "minmax(0,1fr) 80px 100px" : "minmax(0,1fr) 110px 130px";
  if (!reports.length)
    return <Empty title="No reports yet" text="Every measurement you run here (Probe, Compare, Directions & Steering, Context & KV, Doctor) is saved as a static .html page and a .json next to its run. They will be listed here." />;
  return (
      <div className="ul-g12">
        <section className="ul-panel" style={{ gridColumn: sh.narrow ? "span 12" : "span 8", padding: "12px 28px 16px" }}>
          <div className="ul-th" style={{ gridTemplateColumns: cols, height: 40 }}>
            <span>Report</span>
            <span>Type</span>
            <span>Generated</span>
          </div>
          {list.length ? null : <p style={{ fontSize: 13, color: "var(--ink-3)" }}>No {f} reports.</p>}
          {list.map((r, i) => (
            <div
              key={r.file + r.subject}
              className={"ul-tr ul-pick" + (r === sel ? " on" : "")}
              style={{ gridTemplateColumns: cols, minHeight: 58, borderTop: i ? "1px solid var(--row)" : undefined }}
              role="button"
              tabIndex={0}
              aria-pressed={r === sel}
              onClick={() => setPick(r)}
              onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && setPick(r)}
            >
              <span style={{ display: "flex", flexDirection: "column", gap: 3, minWidth: 0 }}>
                <span style={{ fontSize: 13.5, display: "-webkit-box", WebkitLineClamp: 2, WebkitBoxOrient: "vertical", overflow: "hidden" }} title={r.summary}>
                  {[r.subject, r.summary].filter(Boolean).join(" · ")}
                </span>
                <span className="ul-mono" style={{ fontSize: 12.5, color: "var(--ink-3)", overflowWrap: "anywhere" }}>
                  {r.file}
                </span>
              </span>
              <span style={{ fontSize: 13 }}>{r.type}</span>
              <span className="ul-mono" style={{ fontSize: 12.5 }}>
                {r.generated.replace(/ 20\d\d/, "")}
              </span>
            </div>
          ))}
        </section>
        {sel ? <ReportCard r={sel} span={sh.narrow ? 12 : 4} /> : null}
      </div>
  );
}

function ReportCard({ r, span }: { r: Report; span: number }) {
  const lab = useLab();
  const live = lab.mode === "live";
  const path = (lab.pack.machine.reports_dir ? lab.pack.machine.reports_dir.replace("<run>", r.run || "<run>") + "/" : "reports/") + r.file;
  const headline = firstSentence(r.summary);
  return (
    <section className="ul-panel" style={{ gridColumn: `span ${span}`, padding: "24px 28px 28px", display: "flex", flexDirection: "column", gap: 4 }}>
      <span style={{ fontSize: 17, fontWeight: 600, lineHeight: 1.3 }}>{cap(headline || r.file)}</span>
      <span className="ul-mono" style={{ fontSize: 13, color: "var(--ink-2)", marginBottom: 12, overflowWrap: "anywhere" }}>
        {path}
      </span>
      <Spec k="Type" v={r.type} mono={false} />
      <Spec k="Subject" v={r.subject || "—"} mono={false} />
      <Spec k="Generated" v={r.generated || "—"} />
      {r.size ? <Spec k="Size" v={`${r.size} · no scripts`} /> : null}
      {r.sha ? <Spec k="Manifest" v={`sha256 ${r.sha}`} /> : null}
      <span style={{ fontSize: 14, fontWeight: 600, marginTop: 20 }}>Regenerate</span>
      <pre className="ul-code" style={{ margin: "8px 0 0", whiteSpace: "pre-wrap" }}>
        $ {r.command}
      </pre>
      <div style={{ display: "flex", alignItems: "center", gap: 20, marginTop: 16, flexWrap: "wrap" }}>
        {live && r.url ? (
          <a className="ul-btn-o" style={{ textDecoration: "none", color: "var(--ink)" }} href={r.url} target="_blank" rel="noreferrer">
            Open .html ↗
          </a>
        ) : (
          <button className="ul-btn-o" disabled title="The demo pack lists reports; their pages are written by umbra serve on your machine.">
            Open .html ↗
          </button>
        )}
        <button className="ul-ulink" onClick={() => copy(path)}>
          Copy path
        </button>
        {live && r.json ? (
          <a className="ul-ulink" href={r.json} target="_blank" rel="noreferrer">
            JSON
          </a>
        ) : null}
      </div>
    </section>
  );
}

function Settings() {
  const lab = useLab();
  const sh = useShell();
  const m = lab.pack.machine;
  const model = lab.pack.model;
  const runsDir = m.runs_dir || "runs/";
  const rows: [string, string, string, () => void][] = [
    [
      "Runs folder",
      [runsDir, `${lab.pack.runs.length} runs`, m.runs_size].filter(Boolean).join(" · "),
      "Copy restart command",
      () => copy(`umbra serve --runs ${runsDir}`),
    ],
    ["Reports folder", [m.reports_dir || runsDir + "/<run>/reports", `${lab.pack.reports.length} reports`].join(" · "), "Show reports", () => sh.nav("reports")],
    [
      "GPU",
      m.gpu ? `${m.gpu}${m.vram_total_mib ? ` · ${m.vram_total_mib - m.vram_used_mib} MiB free of ${m.vram_total_mib}` : ""}` : model ? (model.gpu_layers !== 0 ? "model offloaded to the GPU" : "model on the CPU") : "no model loaded",
      "Models & Doctor",
      () => sh.nav("doctor"),
    ],
    ["Lens cache", m.lens_cache.path ? `${m.lens_cache.path} · ${m.lens_cache.size} · ${m.lens_cache.models} model${m.lens_cache.models === 1 ? "" : "s"}` : "kept by umbra serve while it runs", "", () => undefined],
    [
      "Demo pack",
      `${lab.pack.provenance === "live" ? "built in" : lab.pack.provenance} · ${m.demo_pack || "Qwen3-4B"}`,
      "Start demo",
      () => {
        window.location.search = "?demo=1";
      },
    ],
  ];
  return (
    <section className="ul-panel" style={{ maxWidth: 940, padding: "10px 28px" }}>
      {rows.map(([k, v, a, go], i) => (
        <div key={k} style={{ display: "grid", gridTemplateColumns: "150px minmax(0,1fr) auto", alignItems: "center", gap: 16, minHeight: 58, borderTop: i ? "1px solid var(--row)" : undefined }}>
          <span style={{ fontSize: 13.5 }}>{k}</span>
          <span className="ul-mono" style={{ fontSize: 13, overflowWrap: "anywhere" }}>
            {v}
          </span>
          {a ? (
            <button className="ul-btn sm" onClick={go}>
              {a}
            </button>
          ) : (
            <span />
          )}
        </div>
      ))}
      <p style={{ margin: "6px 0 14px", fontSize: 12.5, color: "var(--ink-3)" }}>
        The folders are set when the service starts: <span className="ul-mono">umbra serve --runs &lt;folder&gt;</span>. Nothing here is sent anywhere.
      </p>
    </section>
  );
}

function Connect() {
  const lab = useLab();
  const sh = useShell();
  const runs = lab.mode === "live" && lab.pack.machine.runs_dir ? lab.pack.machine.runs_dir : "runs/";
  const cmd = `claude mcp add umbra -- umbra mcp --runs ${runs}`;
  const json = JSON.stringify({ mcpServers: { umbra: { command: "umbra", args: ["mcp", "--runs", runs] } } }, null, 2);
  return (
    <div className="ul-g12">
      <section className="ul-panel" style={{ gridColumn: sh.narrow ? "span 12" : "span 6", padding: "24px 28px 28px", display: "flex", flexDirection: "column", gap: 10 }}>
        <span style={{ fontSize: 17, fontWeight: 600 }}>Connect an agent</span>
        <span style={{ fontSize: 13, color: "var(--ink-2)" }}>umbra mcp runs over stdio on this machine. Nothing leaves it.</span>
        <span style={{ fontSize: 14, fontWeight: 600, marginTop: 10 }}>Claude Code</span>
        <div style={{ position: "relative" }}>
          <pre className="ul-code" style={{ margin: 0, whiteSpace: "pre-wrap" }}>
            $ {cmd}
          </pre>
          <button className="ul-btn sm" style={{ position: "absolute", top: 8, right: 8 }} onClick={() => copy(cmd)}>
            Copy
          </button>
        </div>
        <span style={{ fontSize: 14, fontWeight: 600, marginTop: 10 }}>Cursor and Claude Desktop</span>
        <div style={{ position: "relative" }}>
          <pre className="ul-code" style={{ margin: 0 }}>
            {json}
          </pre>
          <button className="ul-btn sm" style={{ position: "absolute", top: 8, right: 8 }} onClick={() => copy(json)}>
            Copy
          </button>
        </div>
        <span style={{ fontSize: 12.5, color: "var(--ink-3)", marginTop: 6 }}>
          Every screen's Repeat button shows the same call as an MCP tool, next to the CLI and Python.
        </span>
      </section>
      <section className="ul-panel" style={{ gridColumn: sh.narrow ? "span 12" : "span 6", padding: "24px 28px 20px" }}>
        <span style={{ fontSize: 17, fontWeight: 600 }}>{MCP_TOOLS.length} tools</span>
        <div style={{ marginTop: 12 }}>
          {MCP_TOOLS.map(([n, d]) => (
            <div key={n} style={{ display: "grid", gridTemplateColumns: "144px minmax(0,1fr)", gap: 16, alignItems: "center", minHeight: 43, borderTop: "1px solid var(--row)" }}>
              <span className="ul-mono" style={{ fontSize: 13.5, fontWeight: 600 }}>
                {n}
              </span>
              <span style={{ fontSize: 13 }}>{d}</span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
