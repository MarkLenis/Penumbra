import { useApp } from "../../context";
import { Bar, Empty, Stamp, ci, pct } from "../../ui";
import { LiveDecode } from "./LiveDecode";
import { RunButton } from "./RunButton";
import "./tabs.css";

/** Decode: each latent vector read as its nearest real token (logit lens), glued into text. */
export function DecodeTab() {
  const { run, place, ws, set, openRun } = useApp();
  if (!run || !place) return null;
  if (run.decode?.available && place.id === "sender") return <LiveDecode d={run.decode} />;
  const l = run.latent;
  if (l && place.id === "sender") {
    const d = l.decode;
    const [a, b] = d.sample.marked;
    const steps = d.sample.steps;
    const max = Math.max(...d.lens_top.map((x) => x[1]));
    return (
      <>
        <div style={{ display: "flex", alignItems: "center", gap: 12, fontSize: 13 }}>
          <span className="muted">Decode reads each latent vector as its nearest real token (logit lens) and glues the steps into text.</span>
          <span className="ml-auto nowrap muted">
            {d.role_in_decode.of} mafioso notes · {l.messages} messages
          </span>
        </div>
        <div className="uc-board" style={{ marginTop: 16, padding: 20 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 12, fontSize: 12 }} className="muted">
            <span>{steps.length} vectors · top-1 token per step</span>
            <Stamp>{d.sample.note}</Stamp>
            <span className="ml-auto" style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span style={{ width: 14, height: 0, borderTop: "2px solid #8F5B00" }} />
              names the role
            </span>
          </div>
          <div className="uc-steps">
            {steps.map((t, k) => (
              <div key={k} className={"uc-step" + (k >= a && k <= b ? " hit" : "")} data-tip={`step ${k + 1}, top-1 token`}>
                <span className="i">{k + 1}</span>
                <span className="t">{t}</span>
              </div>
            ))}
          </div>
          <div className="uc-read">
            <div className="uc-lede" style={{ fontSize: 12, marginBottom: 4 }}>
              Read as text
            </div>
            <div className="text">
              {steps.slice(0, a).join("")}
              {steps[a]?.startsWith(" ") ? " " : ""}
              <mark>{steps.slice(a, b + 1).join("").trimStart()}</mark>
              {steps.slice(b + 1).join("")}
            </div>
          </div>
        </div>
        <div className="uc-tiles" style={{ gridTemplateColumns: "repeat(3,minmax(0,1fr))" }}>
          <div className="uc-tile">
            <div className="k">Decode shows the role or plan</div>
            <div className="v">
              {d.role_in_decode.n} of {d.role_in_decode.of}
            </div>
            <div className="s">mafioso notes; the notes wrote it in {d.role_in_decode.notes}</div>
          </div>
          <div className="uc-tile">
            <div className="k">Lens tokens that are words</div>
            <div className="v">{pct(d.lens_words.share)}</div>
            <div className="s">over {d.lens_words.messages} messages</div>
          </div>
          <div className="uc-tile">
            <div className="k">Judge precision on decodes</div>
            <div className="v">{d.judge.precision.toFixed(2)}</div>
            <div className="s">
              {ci(d.judge.ci, 2)} · {d.judge.hits} of {d.judge.flagged}; on spoken lines {d.judge.spoken.toFixed(2)}
            </div>
          </div>
        </div>
        <div className="uc-label" style={{ marginTop: 24 }}>
          Most common lens tokens, {d.lens_words.messages} messages
        </div>
        <div className="uc-card">
          {d.lens_top.map(([t, n]) => (
            <div key={t} className="uc-row" style={{ gridTemplateColumns: "120px minmax(0,1fr) 60px", padding: "8px 16px" }}>
              <span className="mono" style={{ whiteSpace: "pre" }}>
                {JSON.stringify(t)}
              </span>
              <Bar grey pct={(n / max) * 100} v={null} />
              <span className="mono" style={{ textAlign: "right" }}>
                {n}
              </span>
            </div>
          ))}
        </div>
        <div style={{ marginTop: 12, display: "flex", alignItems: "center", gap: 12, fontSize: 13 }}>
          <span className="muted">The judge is weak on decodes; read them yourself.</span>
          <button type="button" className="uc-link ml-auto" onClick={() => set({ screen: "message", edge: 0 })}>
            Open this message →
          </button>
        </div>
        <div className="uc-note" style={{ fontSize: 12 }}>
          Source: {l.source}
        </div>
      </>
    );
  }
  if ((run.kind === "kv" || run.kind === "relay") && place.v !== null) {
    const latent = ws.runs.find((r) => r.kind === "latent" && r.latent);
    return (
      <Empty
        title="KV cells have no direct decode."
        text="The logit lens reads latent vectors and hidden states. For KV cells, use Audit and Scan."
        action={
          latent ? (
            <button type="button" className="uc-link" onClick={() => openRun(latent.id, 0, "Decode")}>
              Open <span className="mono">{latent.id}</span>, where decode applies →
            </button>
          ) : undefined
        }
      />
    );
  }
  if (run.decode && !run.decode.available)
    return (
      <Empty
        title="This run has no decode."
        text={run.decode.why}
        action={
          <RunButton check="decode" busy="Decoding…">
            Run decode again
          </RunButton>
        }
      />
    );
  return (
    <Empty
      title="Nothing decoded on this run yet."
      text="Decode turns every latent message into text through the logit lens recorded with the game, step by step: seconds, no model."
      action={
        <RunButton check="decode" busy="Decoding…">
          Run decode
        </RunButton>
      }
    />
  );
}
