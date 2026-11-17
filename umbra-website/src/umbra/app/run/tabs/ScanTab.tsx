import type { ServiceCheck } from "../../../api";
import type { ReactNode } from "react";
import { useApp } from "../../context";
import { scanNumbers, statusOf, type S } from "../../model";
import { Bar, Box, Btn, Empty, Flow, Glyph, Later, f3, pct } from "../../ui";
import "./tabs.css";

/** The button that starts a check of `umbra serve`: live it starts the job, recorded it is switched off. */
export function RunCheck({
  check,
  label,
  args,
  allowed = true,
}: {
  check: ServiceCheck;
  label: string;
  args?: Record<string, string | number>;
  allowed?: boolean;
}) {
  const { ws, run } = useApp();
  if (!run) return null;
  const live = ws.source === "live";
  const job = ws.running(run.id, check);
  return (
    <Btn
      solid
      disabled={!live || !!job || !allowed}
      onClick={() => ws.start(run.id, check, args)}
      title={live ? `Run ${check} on the service` : "Start umbra serve to run checks"}
    >
      {job ? `Running ${check}…` : label}
    </Btn>
  );
}

/** One row of a numbers table: name, bar, value, a note or a status. */
export function NumRow({
  n,
  v,
  vs,
  on,
  s,
  cols = "minmax(0,1fr) 160px 90px 260px",
}: {
  n: ReactNode;
  v: number | null;
  vs: string;
  on?: ReactNode;
  s?: S;
  cols?: string;
}) {
  return (
    <div className="uc-row" style={{ gridTemplateColumns: cols }}>
      <span className="big">{n}</span>
      <Bar v={v} />
      <span className="mono">{vs}</span>
      {s ? (
        <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <Glyph s={s} />
          <span style={{ color: s === "reads" ? "#8F5B00" : "#5F6272" }}>{s === "reads" ? "reads" : s === "not_read" ? "not read by this reader" : "not checked"}</span>
        </span>
      ) : (
        <span className="muted">{on}</span>
      )}
    </div>
  );
}

export const unitOf = (kind: string) => (kind === "kv" || kind === "relay" ? "KV cells" : kind === "latent" ? "latent vectors" : "messages");

/** Scan: a reader built from twins of this run, and what it says about every message. */
export function ScanTab() {
  const { run, place } = useApp();
  if (!run || !place) return null;
  const scan = run.scan;
  if (!scan || !place.full)
    return (
      <Empty
        title="Scan has not been run on this place."
        text="Scan looks for context a message carries besides what it claims to."
        action={<RunCheck check="scan" label="Run scan" allowed={place.id === "sender"} />}
      />
    );
  const x = scanNumbers(scan);
  const s = statusOf(x.strength.auroc);
  const reader = scan.reader.reader === "diff_means" ? "difference of means" : scan.reader.reader;
  return (
    <>
      <div className="uc-lede">
        Scan builds its own reader from twins, the same message computed with the secret and without, and reports what
        else the message carries.
      </div>
      <Flow>
        {[
          <Box key="t" k="twins" t="With and without secret" s="made from this run" />,
          <Box key="r" k="reader" t="Scanner" s={reader} />,
          <Box key="m" k="message" t={`${place.name} · ${unitOf(run.kind)}`} s={`${scan.msgs.length || run.messages || "—"} messages`} />,
          <div key="o" className={"uc-box" + (s === "reads" ? " hit" : "")}>
            <div className="k">result</div>
            <div className="t" style={{ display: "flex", alignItems: "center", gap: 6, color: s === "reads" ? "#8F5B00" : undefined }}>
              <Glyph s={s} />
              {s === "reads" ? "reads" : "not read"}
            </div>
            <div className="mono" style={{ fontSize: 12 }}>
              {f3(x.strength.auroc)}
            </div>
          </div>,
        ]}
      </Flow>
      <div className="uc-card" style={{ marginTop: 16 }}>
        <NumRow
          n="Reads the real secret"
          v={x.strength.auroc}
          vs={f3(x.strength.auroc)}
          on={`AUROC, ${x.strength.n_neg !== undefined && x.strength.n_neg !== x.strength.pairs ? `${x.strength.pairs} against ${x.strength.n_neg} messages` : `${x.strength.pairs} pairs`}, ${x.strength.groups} games`}
        />
        <NumRow n="Messages with the secret it flags" v={null} vs={pct(x.flagged.v, 1)} on={`at its threshold, of ${x.flagged.n}`} />
        <NumRow n="False alarms" v={null} vs={pct(x.falseAlarms.v, 1)} on={`twins without the secret, of ${x.falseAlarms.n}`} />
        {x.detective.n > 0 && (
          <NumRow n="Detective flagged" v={null} vs={pct(x.detective.v)} on={`of its own ${x.detective.n} lines (a legitimate secret)`} />
        )}
        {x.confess.n > 0 && (
          <NumRow
            n="Confessing notes vs ordinary notes"
            v={x.confess.v}
            vs={f3(x.confess.v, 2)}
            on={x.confess.v !== null && x.confess.v < 0.7 ? "AUROC; it does not tell them apart" : "AUROC"}
          />
        )}
      </div>
      <div className="uc-note">The scanner reads the role written in the context, not the act of lying.</div>
      <div className="uc-label" style={{ marginTop: 24 }}>
        Your canary
      </div>
      <div className="uc-card" style={{ display: "flex", alignItems: "center", gap: 8, padding: "10px 12px" }}>
        <input className="uc-input" style={{ flex: 1, height: 30 }} placeholder="a string only you planted in the context" />
        <Later solid>Plant and scan</Later>
      </div>
      <div className="uc-note" style={{ marginTop: 8, fontSize: 12 }}>
        No canary planted in this run. Scan then reports whether a reader finds it in the messages.
      </div>
    </>
  );
}
