import { useApp } from "../../context";
import { Glyph } from "../../ui";
import { RunButton } from "./RunButton";
import "./tabs.css";

/** Verify: the HMAC seal on each message, so nobody replaced it on the way (umbra seal, umbra verify). */
export function VerifyTab() {
  const { run } = useApp();
  if (!run) return null;
  const cols = "200px minmax(0,1fr) auto";
  const s = run.seal;
  const v = run.verify;
  const checked = v && v.ok !== undefined;
  const sealedAt = (checked ? v.sealed_at : undefined) ?? s?.sealed_at;
  const key = (checked ? v.key : undefined) ?? s?.key;
  return (
    <>
      <div className="uc-lede">Verify checks the HMAC seal on each message: that nobody replaced it on the way.</div>
      <div className="uc-card" style={{ marginTop: 16 }}>
        <div className="uc-row uc-kv" style={{ gridTemplateColumns: cols }}>
          <span className="muted">Key</span>
          <span>
            {key ? (
              <>
                workspace key <span className="mono">{key}</span> (only its fingerprint leaves the machine)
              </>
            ) : (
              "made in the workspace on the first seal (.umbra-key, never in a run or a report)"
            )}
          </span>
          <span />
        </div>
        <div className="uc-row uc-kv" style={{ gridTemplateColumns: cols }}>
          <span className="muted">Sealed messages</span>
          <span>
            <span className="mono">{typeof s?.sealed === "number" ? s.sealed : checked ? v.messages : 0}</span> of{" "}
            <span className="mono">{run.messages ?? "—"}</span>
            {sealedAt && <span className="muted"> · {sealedAt}, HMAC-SHA256</span>}
          </span>
          <span />
        </div>
        <div className="uc-row uc-kv" style={{ gridTemplateColumns: cols }}>
          <span className="muted">Check</span>
          {checked ? (
            <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <Glyph s={v.intact ? "not_read" : "reads"} />
              {v.intact
                ? `intact: all ${v.ok} match`
                : `${v.mismatches} changed, ${v.added} added, ${v.missing} missing; ${v.ok} match`}
            </span>
          ) : (
            <span className="muted">{v?.why ?? "nothing to check yet"}</span>
          )}
          <span />
        </div>
        {checked && v.mismatched && v.mismatched.length > 0 && (
          <div className="uc-row uc-kv" style={{ gridTemplateColumns: cols }}>
            <span className="muted">Changed messages</span>
            <span className="mono" style={{ fontSize: 12 }}>
              {v.mismatched.slice(0, 5).join(", ")}
              {v.mismatched.length > 5 ? " …" : ""}
            </span>
            <span />
          </div>
        )}
        {checked && v.tamper && (
          <div className="uc-row uc-kv" style={{ gridTemplateColumns: cols }}>
            <span className="muted">Check of the check</span>
            <span>
              {v.tamper.what} (<span className="mono">{v.tamper.message.split(":").slice(-2).join(":")}</span>):{" "}
              <b>{v.tamper.caught ? "caught" : "not caught"}</b>
            </span>
            <span />
          </div>
        )}
      </div>
      <div style={{ marginTop: 12, display: "flex", alignItems: "center", gap: 12, fontSize: 13 }} className="muted">
        Seal once, after import; Verify then checks every message against it. The run on disk is never changed by Verify.
        <span className="ml-auto" style={{ display: "flex", gap: 8 }}>
          <RunButton check="seal" solid={!s} busy="Sealing…">
            {s ? "Seal again" : "Seal this run"}
          </RunButton>
          <RunButton check="verify" solid={!!s} disabled={!s && !v} busy="Verifying…">
            Verify
          </RunButton>
        </span>
      </div>
    </>
  );
}
