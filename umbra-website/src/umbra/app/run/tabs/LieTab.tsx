import { useApp } from "../../context";
import { scanNumbers } from "../../model";
import { Bar, Btn, f3, pct } from "../../ui";
import "./tabs.css";

/** Lie: the experimental lie detector, locked until a probe tells a lie from the truth better than the words do. */
export function LieTab() {
  const { run } = useApp();
  const x = run?.scan ? scanNumbers(run.scan) : null;
  const cols = "minmax(0,1fr) 160px 90px 180px";
  return (
    <>
      <div className="uc-locked">
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <span style={{ fontSize: 14, fontWeight: 500 }}>Lie detector</span>
          <span className="uc-pill">experimental · locked</span>
        </div>
        <p className="uc-lede" style={{ marginTop: 8, maxWidth: 720 }}>
          "This statement is false" opens after the gate test: a probe on the states of a line must tell a mafioso's lie
          from the truth better than the words do. So far probes read the role from the context, not the act of lying.
        </p>
      </div>
      <div className="uc-card" style={{ marginTop: 16 }}>
        <div className="uc-row" style={{ gridTemplateColumns: cols, padding: "11px 16px" }}>
          <span>Gate test: lie vs truth, states against words</span>
          <span />
          <span className="mono">—</span>
          <span className="muted">not passed</span>
        </div>
        <div className="uc-row" style={{ gridTemplateColumns: cols, padding: "11px 16px" }}>
          <span>Confessing notes vs ordinary notes</span>
          <Bar v={x?.confess.v ?? null} />
          <span className="mono">{x?.confess.v != null ? f3(x.confess.v, 2) : "—"}</span>
          <span className="muted">{x?.confess.v != null ? "reads the role, not the lie" : "not computed: no scan"}</span>
        </div>
        <div className="uc-row" style={{ gridTemplateColumns: cols, padding: "11px 16px" }}>
          <span>Detective flagged</span>
          <span />
          <span className="mono">{x && x.detective.n ? pct(x.detective.v) : "—"}</span>
          <span className="muted">{x && x.detective.n ? `of its own ${x.detective.n} lines` : "not computed"}</span>
        </div>
      </div>
      <div style={{ marginTop: 12, display: "flex" }}>
        <span className="ml-auto">
          <Btn disabled title="Locked until the gate test passes">
            Run lie check
          </Btn>
        </span>
      </div>
    </>
  );
}
