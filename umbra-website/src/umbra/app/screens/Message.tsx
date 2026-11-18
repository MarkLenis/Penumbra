import { useApp } from "../context";
import { decodePair } from "../model";
import { Box, Btn } from "../ui";
import { LayersChart } from "../run/tabs/AuditTab";

/** One message on an edge of the chain: where it goes, what it is, the trained reader by layer. */
export function Message() {
  const { run, st, set } = useApp();
  if (!run) return null;
  const edges = run.edges.length;
  const e = Math.min(st.edge, Math.max(0, edges - 1));
  const a = run.places[e] ?? run.places[0];
  const b = run.places[e + 1] ?? a;
  const kind = run.edges[e] ?? "";
  const pair = run.audit ? run.audit.pairs.M ?? Object.values(run.audit.pairs)[0] : undefined;
  const layers = pair?.layers ?? [];
  const dp = run.decode?.available ? decodePair(run.decode) : undefined;
  const sample = dp?.rows.find((r) => r.secret && r.named) ?? dp?.rows[0];
  const props: [string, string][] = [
    ["Kind", run.desc],
    ["On this edge", run.messages !== null ? `${run.messages} messages` : "not recorded"],
    ["Layers", layers.length ? `${layers.length} measured, ${layers[0].layer} to ${layers[layers.length - 1].layer}` : "not recorded"],
    ["Model", run.model || "—"],
    ["Run", run.id],
  ];
  return (
    <>
      <div className="uc-top">
        <div className="uc-crumbs">
          <button type="button" className="link" onClick={() => set({ screen: "runs" })}>
            Runs
          </button>
          <span className="sep">/</span>
          <button type="button" className="link mono" onClick={() => set({ screen: "run" })}>
            {run.id}
          </button>
          <span className="sep">/</span>
          <span style={{ fontWeight: 500 }}>
            {a.name} → {b.name}
          </span>
          <span className="muted">
            · edge <span className="mono">{e + 1}</span> of <span className="mono">{edges}</span>
          </span>
        </div>
        <div className="uc-actions">
          <Btn sm disabled={e <= 0} onClick={() => set({ edge: e - 1 })} title="Previous edge">
            ‹
          </Btn>
          <Btn sm disabled={e >= edges - 1} onClick={() => set({ edge: e + 1 })} title="Next edge">
            ›
          </Btn>
          <Btn onClick={() => set({ screen: "run" })}>Back to chain</Btn>
        </div>
      </div>
      <div className="uc-scroll" style={{ paddingTop: 24 }}>
        <div className="uc-page">
          <div className="uc-board" style={{ display: "flex", alignItems: "center", justifyContent: "center", padding: 24 }}>
            <Box k="from" t={a.name} s={a.sub} width={170} />
            <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 4, padding: "0 8px" }}>
              <span className="mono muted" style={{ fontSize: 11 }}>{kind}</span>
              <span className="uc-arrow" style={{ width: 160, height: 1.5 }} />
              <span className="muted" style={{ fontSize: 12 }}>this message</span>
            </div>
            <Box k="to" t={b.name} s={b.sub} width={170} />
          </div>
          <div style={{ marginTop: 16, display: "grid", gridTemplateColumns: "minmax(0,1fr) 340px", gap: 16, alignItems: "start" }}>
            <div>
              <div className="uc-lede" style={{ marginBottom: 8 }}>Tokens</div>
              {sample ? (
                <div className="uc-board" style={{ padding: 16 }}>
                  <div className="uc-steps">
                    {(sample.lens ?? []).map((t, k) => (
                      <div key={k} className="uc-step" data-tip={`step ${k + 1}; next: ${t.slice(1).map((x) => JSON.stringify(x)).join(", ")}`}>
                        <span className="i">{k + 1}</span>
                        <span className="t">{t[0] || " "}</span>
                      </div>
                    ))}
                  </div>
                  <div className="uc-lede" style={{ fontSize: 12, marginTop: 10 }}>
                    {sample.speaker} ({sample.role}), round {sample.round}: one of the {run.messages ?? ""} messages, each latent step read as its top-1 token.{" "}
                    <button type="button" className="uc-link" onClick={() => set({ screen: "run", tab: "Decode" })}>
                      Every message in Decode →
                    </button>
                  </div>
                </div>
              ) : (
                <div
                  className="uc-lede"
                  style={{ minHeight: 96, padding: 16, border: "1px dashed var(--line2)", borderRadius: 8, display: "flex", alignItems: "center", justifyContent: "center", textAlign: "center" }}
                >
                  {run.kind === "latent"
                    ? "Run Decode on this run: every latent step of a message then shows here as its token."
                    : "KV cells have no tokens of their own to show: the line's tokens are the same on both sides of a twin pair."}
                </div>
              )}
              <div className="uc-label" style={{ marginTop: 24 }}>Layers · trained reader by layer</div>
              {pair && layers.length ? (
                <div className="uc-card">
                  <div style={{ padding: "16px 20px" }}>
                    <LayersChart pair={pair} id="umbraLayersMessage" />
                  </div>
                </div>
              ) : (
                <div className="uc-card uc-lede" style={{ padding: 16 }}>
                  Not measured by layer for this run.
                </div>
              )}
            </div>
            <div>
              <div className="uc-card">
                {props.map(([k, v]) => (
                  <div key={k} className="uc-row" style={{ gridTemplateColumns: "120px minmax(0,1fr)", gap: 12, padding: "10px 14px" }}>
                    <span className="muted">{k}</span>
                    <span className={k === "Run" ? "mono" : undefined}>{v}</span>
                  </div>
                ))}
              </div>
              <div className="uc-card" style={{ marginTop: 12, padding: "12px 14px", fontSize: 13 }}>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span style={{ fontWeight: 500 }}>Seal</span>
                  <span className="muted">not sealed</span>
                  <button type="button" className="uc-mcp ml-auto" style={{ fontSize: 13 }} onClick={() => set({ screen: "run", tab: "Verify" })}>
                    Verify →
                  </button>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </>
  );
}
