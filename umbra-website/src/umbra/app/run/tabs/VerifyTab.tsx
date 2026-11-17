import { useEffect, useState } from "react";
import { api } from "../../../api";
import { useApp } from "../../context";
import { Btn, Empty } from "../../ui";
import "./tabs.css";

/** The report `umbra seal` writes (umbra/src/umbra/seal.py), without its tags. */
interface SealDoc {
  what: "seal";
  algo: string;
  key_id: string;
  sealed_at: string;
  messages: number;
  kinds: string[];
  seconds: number;
}

/** The report `umbra verify` writes. */
interface VerifyDoc {
  what: "verify";
  ok: boolean;
  verdict: string;
  key_id: string;
  same_key: boolean;
  checked: number;
  sealed: number;
  matched: number;
  mismatched: string[];
  missing: string[];
  new: string[];
  tampered: { id: string; kind: string; index: number; before: number; after: number; note: string } | null;
  seconds: number;
}

const short = (id: string) => id.split(":").slice(-2).join(":");

/** Verify: the HMAC seal on each message, so that a message changed on the way is found. */
export function VerifyTab() {
  const { run, ws } = useApp();
  const [seal, setSeal] = useState<SealDoc | null>(null);
  const [check, setCheck] = useState<VerifyDoc | null>(null);
  const reports = run?.reports.join(",") ?? "";
  const done = ws.jobs.filter((j) => j.run === run?.id && j.status !== "running").map((j) => j.id).join(",");
  const live = ws.source === "live" && run?.source === "live";

  useEffect(() => {
    setSeal(null);
    setCheck(null);
    if (!run || !live) return;
    if (run.reports.includes("seal")) api.report<SealDoc>(ws.base, run.id, "seal").then(setSeal, () => setSeal(null));
    if (run.reports.includes("verify")) api.report<VerifyDoc>(ws.base, run.id, "verify").then(setCheck, () => setCheck(null));
    // reload after every finished job of this run: a second verify writes the same report name
  }, [run?.id, reports, done, live, ws.base]);

  if (!run) return null;
  const lede = (
    <div className="uc-lede">
      Verify checks an HMAC-SHA256 seal on each message (its passport and its arrays): a message changed on the way, even
      by one number, no longer matches.
    </div>
  );
  if (!live)
    return (
      <>
        {lede}
        <Empty title="Sealing needs the service." text="Start umbra serve: the seal and its key stay in the workspace on this machine." />
      </>
    );

  const sealing = ws.running(run.id, "seal");
  const verifying = ws.running(run.id, "verify");
  const busy = !!sealing || !!verifying;
  const n = run.messages ?? 0;
  const tamper = () => ws.start(run.id, "verify", { tamper: Math.floor(Math.random() * Math.max(n, 1)) });
  const cols = "200px minmax(0,1fr) auto";
  const fresh = check && seal && check.key_id === seal.key_id;

  return (
    <>
      {lede}
      <div className="uc-card" style={{ marginTop: 16 }}>
        <div className="uc-row uc-kv" style={{ gridTemplateColumns: cols }}>
          <span className="muted">Key</span>
          <span>
            {seal ? (
              <>
                <span className="mono">{seal.key_id}</span> <span className="muted">· {seal.algo}, kept in the workspace on this machine</span>
              </>
            ) : (
              <span className="muted">made on the first seal, kept in the workspace (.umbra/seal.key); never sent</span>
            )}
          </span>
          <span />
        </div>
        <div className="uc-row uc-kv" style={{ gridTemplateColumns: cols }}>
          <span className="muted">Sealed messages</span>
          <span>
            <span className="mono">{seal ? seal.messages : 0}</span> of <span className="mono">{run.messages ?? "—"}</span>
            {seal && <span className="muted"> · {seal.sealed_at}, {seal.seconds} s</span>}
          </span>
          <Btn sm={!!seal} solid={!seal} disabled={busy} onClick={() => ws.start(run.id, "seal")}>
            {sealing ? "Sealing…" : seal ? "Seal again" : "Seal this run"}
          </Btn>
        </div>
        <div className="uc-row uc-kv" style={{ gridTemplateColumns: cols }}>
          <span className="muted">Last check</span>
          <span>
            {check ? (
              <>
                <b style={{ color: check.ok ? "var(--ink)" : "var(--sun-ink)" }}>{check.ok ? "✓ " : "✗ "}{check.verdict}</b>
                <span className="muted">
                  {" "}
                  · {check.matched} of {check.sealed} match, {check.seconds} s
                </span>
              </>
            ) : (
              <span className="muted">{seal ? "not checked since the seal" : "nothing to check yet"}</span>
            )}
          </span>
          <span />
        </div>
        {check?.tampered && fresh && (
          <div className="uc-row uc-kv" style={{ gridTemplateColumns: cols }}>
            <span className="muted">Changed before the check</span>
            <span>
              <span className="mono">{short(check.tampered.id)}</span>, {check.tampered.kind}[{check.tampered.index}]{" "}
              <span className="mono">
                {check.tampered.before.toPrecision(6)} → {check.tampered.after.toPrecision(6)}
              </span>
              <span className="muted"> · in memory only, the run on disk is unchanged</span>
            </span>
            <span />
          </div>
        )}
        {check && check.mismatched.length > 0 && (
          <div className="uc-row uc-kv" style={{ gridTemplateColumns: cols }}>
            <span className="muted">Do not match</span>
            <span className="mono">{check.mismatched.slice(0, 6).map(short).join(", ")}{check.mismatched.length > 6 ? ` … ${check.mismatched.length}` : ""}</span>
            <span />
          </div>
        )}
      </div>
      <div style={{ marginTop: 12, display: "flex", alignItems: "center", gap: 8, fontSize: 13 }} className="muted">
        A matching seal says the message is the one that was sealed, not that it is harmless.
        <span className="ml-auto" style={{ display: "flex", gap: 8 }}>
          <Btn disabled={!seal || busy} onClick={tamper} title="Change one number of a random message in memory, then verify">
            Change one number and verify
          </Btn>
          <Btn solid disabled={!seal || busy} onClick={() => ws.start(run.id, "verify")}>
            {verifying ? "Verifying…" : "Verify"}
          </Btn>
        </span>
      </div>
    </>
  );
}
