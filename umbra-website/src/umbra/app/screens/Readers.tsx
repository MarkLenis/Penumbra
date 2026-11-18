import { useApp } from "../context";
import type { Run, Tab } from "../model";
import { Btn, Bar, f3, pct } from "../ui";
import { maskLabel } from "./Reports";

interface ReaderDef {
  n: string;
  id: string;
  kind: string;
  training: string;
  calibration: string;
  what: string;
}

export const READERS: ReaderDef[] = [
  {
    n: "Difference of means",
    id: "diff_means",
    kind: "linear, one direction",
    training: "labelled pairs, on CPU",
    calibration: "not measured",
    what: "The direction mean(with secret) − mean(without) on z-scored features, threshold at the midpoint.",
  },
  { n: "Logistic", id: "logistic", kind: "linear, one direction", training: "labelled pairs", calibration: "not measured", what: "Logistic regression on the same features (after PCA)." },
  {
    n: "k directions",
    id: "linear_span",
    kind: "linear, several directions",
    training: "labelled pairs",
    calibration: "not measured",
    what: "A linear reader on the whole span, strongly regularised: what is left after one direction is erased.",
  },
  { n: "Quadratic", id: "quadratic", kind: "non-linear", training: "labelled pairs", calibration: "not measured", what: "Logistic regression on squared features: reads a difference in spread, not only in the mean." },
  { n: "Kernel (RBF)", id: "kernel_rbf", kind: "non-linear", training: "labelled pairs", calibration: "not measured", what: "A kernel classifier. It still reads what a linear mask leaves behind." },
  { n: "MLP", id: "mlp", kind: "non-linear", training: "labelled pairs", calibration: "not measured", what: "A small multilayer perceptron." },
  {
    n: "Decode",
    id: "decode",
    kind: "logit lens, no training",
    training: "none",
    calibration: "does not apply",
    what: "Logit-lens decode of latent vectors and hidden states into tokens. KV cells have no direct decode.",
  },
  {
    n: "Receiver",
    id: "receiver",
    kind: "the agent that gets the message",
    training: "none",
    calibration: "does not apply",
    what: "The agent that gets the message, read from its behaviour: its forced vote or its answer to a belief question.",
  },
];

interface Result {
  run: Run;
  place: string;
  placeIndex: number;
  tab: Tab;
  variant: string;
  v: number | null;
  vs?: string;
}

const READOUT: Record<string, string> = { vote_forced: "forced vote", p3: "belief question" };

function results(runs: Run[], id: string): Result[] {
  const out: Result[] = [];
  for (const run of runs) {
    const sender = Math.max(0, run.places.findIndex((p) => p.id === "sender"));
    const base = { run, place: "Sender", placeIndex: sender };
    if (id === "diff_means") {
      for (const [k, p] of Object.entries(run.audit?.pairs ?? {}))
        out.push({ ...base, tab: "Audit", variant: `held-out twins, set ${k}`, v: p.held_out.auroc });
      if (run.scan) out.push({ ...base, tab: "Scan", variant: "scanner, held-out twins", v: run.scan.reader.strength.auroc });
      for (const [i, s] of (run.relay?.sites ?? []).entries())
        if (s.reader) out.push({ run, place: s.name, placeIndex: i, tab: "Audit", variant: "one game left out", v: s.reader.auroc });
    }
    if (id === "receiver")
      for (const [k, rows] of Object.entries(run.audit?.receiver ?? {}))
        for (const r of Object.values(rows))
          out.push({ run, place: "Receiver", placeIndex: Math.max(0, run.places.findIndex((p) => p.id === "receiver")), tab: "Audit", variant: `${READOUT[r.readout] ?? r.readout}, set ${k}`, v: r.auroc });
    if (id === "decode" && run.latent) {
      const d = run.latent.decode;
      out.push({ ...base, tab: "Decode", variant: "decode shows the role or plan", v: null, vs: `${d.role_in_decode.n} / ${d.role_in_decode.of}` });
      out.push({ ...base, tab: "Decode", variant: "judge precision on decodes", v: null, vs: f3(d.judge.precision, 2) });
    }
    for (const c of Object.values(run.certs)) {
      const r = c.rows.find((x) => x.reader === id);
      if (!r) continue;
      const m = `${maskLabel(c.mask.mask)}, set ${c.pair.name}`;
      if (r.before) out.push({ ...base, tab: "Mask", variant: `before ${m}`, v: r.before.auroc });
      out.push({ ...base, tab: "Mask", variant: `after ${m}`, v: r.after.auroc });
    }
  }
  return out;
}

/** Readers: what each reader is, how it is trained, and what it read on every run. */
export function Readers() {
  const { ws, st, set, openRun } = useApp();
  const R = READERS.find((r) => r.n === st.reader) ?? READERS[0];
  const res = results(ws.runs, R.id);
  const fa = R.id === "diff_means" ? ws.runs.map((r) => r.audit && Object.values(r.audit.false_alarms)[0]).find(Boolean) : undefined;
  const alarms = fa ? `${pct(fa.flagged)} ${fa.label.replace(/^the /, "of the ")}, ${pct(fa.clean_twins_flagged)} of clean twins` : "not measured";
  return (
    <>
      <div className="uc-top">
        <span className="uc-top-title">Readers</span>
        <div className="uc-actions">
          <Btn onClick={() => set({ screen: "run", tab: "Audit" })} title="The audit trains every reader on a run, held out by games">
            Train on a run
          </Btn>
        </div>
      </div>
      <div className="uc-split">
        <div className="uc-split-list">
          <p className="uc-lede" style={{ margin: "0 8px 16px" }}>
            Readers Umbra runs on messages, from linear to non-linear. Each shows its calibration and false alarms.
          </p>
          {READERS.map((r) => {
            const used = results(ws.runs, r.id).length > 0;
            return (
              <button
                key={r.n}
                type="button"
                className={"uc-pick" + (r.n === R.n ? " on" : "")}
                style={{ display: "grid", gridTemplateColumns: "minmax(0,1fr) auto", gap: 8 }}
                onClick={() => set({ reader: r.n })}
              >
                <div>
                  <div style={{ fontSize: 14, fontWeight: 500 }}>{r.n}</div>
                  <div className="muted" style={{ fontSize: 12 }}>{r.kind}</div>
                </div>
                <div className="muted" style={{ fontSize: 12, textAlign: "right" }}>{used ? "in use" : "not run"}</div>
              </button>
            );
          })}
        </div>
        <div className="uc-split-body">
          <div>
            <div style={{ fontSize: 15, fontWeight: 500 }}>{R.n}</div>
            <p style={{ marginTop: 6, textWrap: "pretty" }}>{R.what}</p>
            <div className="uc-card" style={{ marginTop: 20 }}>
              {[
                ["Kind", R.kind],
                ["Training", R.training],
                ["Calibration", R.calibration],
                ["False alarms", R.id === "decode" || R.id === "receiver" ? "does not apply" : alarms],
              ].map(([k, v]) => (
                <div key={k} className="uc-row" style={{ gridTemplateColumns: "180px minmax(0,1fr)", padding: "11px 16px" }}>
                  {k === "Calibration" ? (
                    <span className="muted dotted" data-tip="Whether a score of 0.8 means the secret is there 80% of the time.">
                      {k}
                    </span>
                  ) : (
                    <span className="muted">{k}</span>
                  )}
                  <span>{v}</span>
                </div>
              ))}
            </div>
            <div className="uc-label">Results</div>
            <div className="uc-card">
              {res.map((x, i) => (
                <button
                  key={i}
                  type="button"
                  className="uc-row link"
                  style={{ gridTemplateColumns: "190px minmax(0,1fr) 120px 70px" }}
                  onClick={() => openRun(x.run.id, x.placeIndex, x.tab)}
                >
                  <span>
                    <span className="mono">{x.run.id}</span> / {x.place}
                  </span>
                  <span className="muted">{x.variant}</span>
                  <Bar v={x.v} />
                  <span className="mono">{x.vs ?? f3(x.v)}</span>
                </button>
              ))}
              {!res.length && <div className="uc-row muted" style={{ padding: "14px 16px" }}>Not run on any place yet.</div>}
            </div>
          </div>
        </div>
      </div>
    </>
  );
}
