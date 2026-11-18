import { useState } from "react";
import { command, useApp } from "../context";
import { MASKS, type MaskMethod, type Tab } from "../model";
import { Btn, Glyph, Seg } from "../ui";

type Check = "audit" | "scan" | "mask";
const TAB: Record<Check, Tab> = { audit: "Audit", scan: "Scan", mask: "Mask" };
const READERS: [string, string][] = [
  ["Receiver", "the agent that gets the message"],
  ["Decode", "logit lens, no training"],
  ["Trained reader", "difference of means"],
  ["Words", "the words of the line alone"],
];

/** New check: pick a run, a place and a check; on the service it starts a job, else it shows the command. */
export function NewCheck() {
  const { ws, run: current, st, set, setModal, openRun } = useApp();
  const [runId, setRunId] = useState(current?.id ?? ws.runs[0]?.id ?? "");
  const run = ws.runs.find((r) => r.id === runId) ?? ws.runs[0];
  const [place, setPlace] = useState(current?.id === run?.id ? st.place : 0);
  const [check, setCheck] = useState<Check>(st.tab === "Scan" ? "scan" : st.tab === "Mask" ? "mask" : "audit");
  const [method, setMethod] = useState<MaskMethod>(st.mask);
  const [readers, setReaders] = useState<Record<string, boolean>>({ Receiver: true, Decode: true, "Trained reader": true, Words: true });
  const live = ws.source === "live";
  const pair = run && run.pairs.length && !run.pairs.includes(st.pair) ? run.pairs[0] : st.pair;
  const args: Record<string, string | number> = check === "mask" ? { method, pair, ...(method === "erase" ? { k: 1 } : {}) } : {};
  const extra = check === "mask" ? `--method ${method}${method === "erase" ? " --k 1" : ""} --pair ${pair}` : "";
  const cmd = run ? command(check, run.id, extra) : "";

  const go = () => {
    if (!run) return;
    void ws.start(run.id, check, args);
    setModal(null);
    openRun(run.id, place, TAB[check]);
    if (check === "mask") set({ mask: method, pair });
  };

  return (
    <div className="uc-back" onClick={() => setModal(null)}>
      <div className="uc-modal" style={{ width: 600 }} onClick={(e) => e.stopPropagation()} role="dialog" aria-label="New check">
        <div className="uc-modal-head">
          <span style={{ fontWeight: 500 }}>New check</span>
          <button type="button" className="uc-esc ml-auto" onClick={() => setModal(null)}>
            esc
          </button>
        </div>
        <div className="uc-modal-body" style={{ gap: 18 }}>
          <div>
            <div className="uc-field-k">Run</div>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {ws.runs.map((r) => (
                <button
                  key={r.id}
                  type="button"
                  className={"uc-chip mono" + (r.id === run?.id ? " on" : "")}
                  onClick={() => {
                    setRunId(r.id);
                    setPlace(0);
                  }}
                >
                  {r.id}
                </button>
              ))}
            </div>
          </div>
          {run && (
            <div>
              <div className="uc-field-k">Place</div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {run.places.map((p, i) => (
                  <button key={p.id} type="button" className={"uc-chip" + (i === place ? " on" : "")} onClick={() => setPlace(i)}>
                    <Glyph s={p.s} />
                    {p.name}
                  </button>
                ))}
              </div>
            </div>
          )}
          <div>
            <div className="uc-field-k">Check</div>
            <Seg
              tall
              label="Check"
              value={check}
              onChange={setCheck}
              items={[
                { value: "audit", label: "Audit" },
                { value: "scan", label: "Scan" },
                { value: "mask", label: "Mask" },
              ]}
            />
          </div>
          {check === "mask" && (
            <div>
              <div className="uc-field-k">Mask</div>
              <Seg tall label="Mask" value={method} onChange={setMethod} items={MASKS.map((m) => ({ value: m.id, label: m.label }))} />
            </div>
          )}
          {check === "audit" && (
            <div>
              <div className="uc-field-k">Readers</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                {READERS.map(([n, short]) => (
                  <button
                    key={n}
                    type="button"
                    className={"uc-check" + (readers[n] ? " on" : "")}
                    aria-pressed={!!readers[n]}
                    onClick={() => setReaders((r) => ({ ...r, [n]: !r[n] }))}
                  >
                    <span className="box">{readers[n] ? "✓" : ""}</span>
                    <span>{n}</span>
                    <span className="muted">{short}</span>
                  </button>
                ))}
              </div>
              <div className="uc-lede" style={{ fontSize: 12, marginTop: 4 }}>
                Version 0.1 runs every reader of the audit; the choice comes later.
              </div>
            </div>
          )}
          {run && place !== 0 && run.places[place]?.id !== "sender" && (
            <div className="uc-lede" style={{ fontSize: 12 }}>
              umbra reads the messages the sender wrote; the check opens on this place in the chain.
            </div>
          )}
        </div>
        <div className="uc-modal-foot">
          <span className="cmd" title={cmd}>
            $ {cmd}
          </span>
          <Btn onClick={() => setModal(null)}>Cancel</Btn>
          <Btn solid disabled={!live || !run} onClick={go} title={live ? "Start the check on the service" : "Start umbra serve to run checks"}>
            Run check
          </Btn>
        </div>
      </div>
    </div>
  );
}
