import { useState } from "react";
import { useApp } from "../../context";
import { Bar, Glyph, ci, f3 } from "../../ui";
import { RunButton } from "./RunButton";
import "./tabs.css";

/** The canary of the Scan tab: plant a known direction into a copy of the messages and see how weak a one the scan's
 * reader still finds (umbra canary). */
export function Canary() {
  const { run } = useApp();
  const c = run?.canary;
  const [text, setText] = useState(c?.canary ?? "");
  if (!run) return null;
  const cols = "160px minmax(0,1fr) 90px 150px 110px";
  return (
    <>
      <div className="uc-label" style={{ marginTop: 24 }}>
        Your canary
      </div>
      <div className="uc-card" style={{ display: "flex", alignItems: "center", gap: 8, padding: "10px 12px" }}>
        <input
          className="uc-input"
          style={{ flex: 1, height: 30 }}
          placeholder="a string only you know, e.g. turquoise-7"
          value={text}
          onChange={(e) => setText(e.target.value)}
        />
        <RunButton check="canary" args={{ text: text || "umbra-canary" }} busy="Planting…">
          Plant and scan
        </RunButton>
      </div>
      {c ? (
        <>
          <div className="uc-card" style={{ marginTop: 12 }}>
            <div className="uc-row head" style={{ gridTemplateColumns: cols }}>
              <div>Strength (Cohen's d)</div>
              <div />
              <div>AUROC</div>
              <div>95% interval</div>
              <div>status</div>
            </div>
            {c.rows.map((r) => (
              <div key={r.strength} className="uc-row" style={{ gridTemplateColumns: cols }}>
                <span className="mono">d = {r.strength}</span>
                <Bar v={r.auroc} />
                <span className="mono">{f3(r.auroc)}</span>
                <span className="mono muted">{ci(r.ci)}</span>
                <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <Glyph s={r.reads ? "reads" : "not_read"} />
                  {r.reads ? "reads" : "not read"}
                </span>
              </div>
            ))}
          </div>
          <div className="uc-note">
            Canary <span className="mono">{c.canary}</span> planted in {c.planted} of {c.messages} messages ({c.groups} games,{" "}
            {c.features} numbers each).{" "}
            {c.smallest_read !== null
              ? `The scan's reader finds it from d = ${c.smallest_read} up; a weaker secret than that can pass it unseen.`
              : "The scan's reader finds it at none of these strengths."}
          </div>
          <div className="uc-note" style={{ fontSize: 12 }}>
            How: {c.how}.
          </div>
        </>
      ) : (
        <div className="uc-note" style={{ marginTop: 8, fontSize: 12 }}>
          No canary planted yet. The string picks a direction; Umbra adds it to a copy of half the messages at five strengths
          and reports the weakest one the scan's reader still finds. The run on disk is not changed.
        </div>
      )}
    </>
  );
}
