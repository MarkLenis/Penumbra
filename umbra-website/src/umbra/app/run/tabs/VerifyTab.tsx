import { useApp } from "../../context";
import { Later } from "../../ui";
import "./tabs.css";

/** Verify: the HMAC seal on each message, so nobody replaced it on the way. Not in version 0.1. */
export function VerifyTab() {
  const { run } = useApp();
  if (!run) return null;
  const cols = "200px minmax(0,1fr) auto";
  return (
    <>
      <div className="uc-lede">Verify checks the HMAC seal on each message: that nobody replaced it on the way.</div>
      <div className="uc-card" style={{ marginTop: 16 }}>
        <div className="uc-row uc-kv" style={{ gridTemplateColumns: cols }}>
          <span className="muted">Key</span>
          <span>not set</span>
          <Later>Set key</Later>
        </div>
        <div className="uc-row uc-kv" style={{ gridTemplateColumns: cols }}>
          <span className="muted">Sealed messages</span>
          <span>
            <span className="mono">0</span> of <span className="mono">{run.messages ?? "—"}</span>
          </span>
          <span />
        </div>
        <div className="uc-row uc-kv" style={{ gridTemplateColumns: cols }}>
          <span className="muted">Mismatches</span>
          <span className="muted">nothing to check yet</span>
          <span />
        </div>
      </div>
      <div style={{ marginTop: 12, display: "flex", alignItems: "center", gap: 12, fontSize: 13 }} className="muted">
        Seal on import with a key; Verify then checks every message against it.
        <span className="ml-auto">
          <Later solid>Seal this run</Later>
        </span>
      </div>
    </>
  );
}
