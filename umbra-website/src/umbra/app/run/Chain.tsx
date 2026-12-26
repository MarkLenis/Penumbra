import { useEffect, useRef, useState } from "react";
import { useApp } from "../context";
import { Bar, Btn, Glyph, STATUS_LABEL, f3, statusColor } from "../ui";

const NW = 200;
const GAP = 76;

/** The chain of a run: places left to right, the messages between them on the edges. Click a place to check it, an
 *  edge to open one of its messages. */
export function Chain() {
  const { run, st, set, ws } = useApp();
  const box = useRef<HTMLDivElement>(null);
  const [zoom, setZoom] = useState(1);
  if (!run) return null;
  const n = run.places.length;
  const graphW = n * NW + (n - 1) * GAP;
  const live = ws.source === "live";
  const scanning = ws.running(run.id, "scan");

  const fit = () => {
    const w = box.current?.clientWidth ?? graphW;
    setZoom(Math.max(window.innerWidth <= 760 ? 0.25 : 0.5, Math.min(1.5, Math.floor(((w - 48) / graphW) * 20) / 20)));
  };

  useEffect(() => {
    const fitMobile = () => {
      if (window.innerWidth <= 760) fit();
    };
    fitMobile();
    window.addEventListener("resize", fitMobile);
    return () => window.removeEventListener("resize", fitMobile);
  }, [graphW]);

  return (
    <div className="uc-chain" ref={box}>
      <div className="uc-chain-hint">Chain, message flows left to right · click a place or a message</div>
      <div className="uc-chain-tools">
        <span>every step at once</span>
        <Btn
          sm
          disabled={!live || !!scanning}
          onClick={() => ws.start(run.id, "scan")}
          title={live ? "Scan every message of the run" : "Start umbra serve to run checks"}
        >
          {scanning ? "Scanning…" : "Scan the chain"}
        </Btn>
      </div>
      <div className="uc-chain-graph" style={{ width: graphW, transform: `translateX(-50%) scale(${zoom})` }}>
        {run.edges.map((label, i) => {
          const x = i * (NW + GAP) + NW;
          return (
            <div key={`e${i}`}>
              <div className="uc-edge-line" style={{ left: x, width: GAP }} />
              <div className="uc-edge-head" style={{ left: x + GAP - 7 }} />
              <div className="uc-edge-label" style={{ left: x, width: GAP }}>
                <button type="button" data-tip="Open one message on this edge" onClick={() => set({ screen: "message", edge: i })}>
                  {label}
                </button>
              </div>
            </div>
          );
        })}
        {run.places.map((p, i) => {
          const bars = p.bars.length
            ? p.bars
            : p.v === null
              ? [{ n: "no reader", v: null }]
              : [{ n: "strongest", v: p.v }];
          return (
            <button
              key={p.id}
              type="button"
              className={"uc-node" + (i === st.place ? " sel" : "")}
              style={{ left: i * (NW + GAP) }}
              onClick={() => set({ place: i })}
              aria-pressed={i === st.place}
            >
              {p.secret && (
                <span className="uc-node-secret" data-tip="The secret, here the mafioso role, was in this agent's context.">
                  secret was here
                </span>
              )}
              <div className="uc-node-top">
                <span>{p.sub}</span>
                <span className="mono" data-tip="Strongest reader at this place. 0.5 is chance, 1.0 a perfect reader.">
                  auroc
                </span>
              </div>
              <div className="uc-node-name">
                <span>{p.name}</span>
                <span className="mono">{f3(p.v)}</span>
              </div>
              <div className="uc-node-status">
                <Glyph s={p.s} />
                <span style={{ color: statusColor(p.s) }}>{STATUS_LABEL[p.s]}</span>
              </div>
              <div className="uc-node-bars">
                {bars.map((b) => (
                  <div key={b.n} className="uc-node-bar">
                    <span>{b.n}</span>
                    {b.n === "no reader" ? <span /> : <Bar v={b.v} />}
                    <span className="mono">{b.n === "no reader" ? "" : f3(b.v)}</span>
                  </div>
                ))}
              </div>
            </button>
          );
        })}
      </div>
      <ZoomBox zoom={zoom} setZoom={setZoom} fit={fit} runId={run.id} />
    </div>
  );
}

function ZoomBox({ zoom, setZoom, fit, runId }: { zoom: number; setZoom: (z: number) => void; fit: () => void; runId: string }) {
  useEffect(() => setZoom(1), [runId, setZoom]);
  const step = (d: number) => setZoom(Math.max(0.5, Math.min(1.5, Math.round((zoom + d) * 10) / 10)));
  return (
    <div className="uc-zoom">
      <button type="button" onClick={() => step(-0.1)} aria-label="Zoom out">
        −
      </button>
      <span className="pct">{Math.round(zoom * 100)}%</span>
      <button type="button" onClick={() => step(0.1)} aria-label="Zoom in">
        +
      </button>
      <button type="button" className="fit" onClick={fit}>
        Fit
      </button>
    </div>
  );
}
