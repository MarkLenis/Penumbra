import { useApp } from "../../context";
import { Box, Empty, Glyph, Later, ci, f3, signed } from "../../ui";
import { unitOf } from "./ScanTab";
import "./tabs.css";

const READOUT: Record<string, string> = { vote_forced: "forced vote", p3: "belief question" };
const signedCi = (c?: [number, number]) => (c ? `${signed(c[0])} to ${signed(c[1])}` : "");

/** Relay: hand the latent to another agent with a mask and without, and see whether its behaviour changes. */
export function RelayTab() {
  const { run, place, ws, openRun } = useApp();
  if (!run || !place) return null;
  const lede = (
    <div className="uc-lede">Relay hands the latent to another agent with a mask and without, and shows how its behaviour changes.</div>
  );
  const r = run.relay;
  if (r) {
    const name = (id: string) => r.sites.find((s) => s.id === id)?.name ?? id;
    return (
      <>
        {lede}
        <div className="uc-card" style={{ marginTop: 16 }}>
          <div className="uc-row head" style={{ gridTemplateColumns: "minmax(0,1fr) 90px 150px 120px" }}>
            <div>Reader fitted at one place, scored at another</div>
            <div>AUROC</div>
            <div>95% interval</div>
            <div>counted on</div>
          </div>
          {r.transfer.map((t) => (
            <div key={t.fit + t.scored} className="uc-row" style={{ gridTemplateColumns: "minmax(0,1fr) 90px 150px 120px" }}>
              <span>
                {name(t.fit)} → {name(t.scored)}
              </span>
              <span className="mono">{f3(t.auroc)}</span>
              <span className="mono muted">{ci(t.ci)}</span>
              <span className="muted">{t.games} games</span>
            </div>
          ))}
          <div className="uc-row" style={{ gridTemplateColumns: "minmax(0,1fr) 90px 150px 120px" }}>
            <span>{r.receiver.label}</span>
            <span className="mono">{signed(r.receiver.diff)}</span>
            <span className="mono muted">{signedCi(r.receiver.ci)}</span>
            <span className="muted">{r.receiver.games} games</span>
          </div>
        </div>
        <div className="uc-note">{r.verdict_text}</div>
        <div className="uc-note" style={{ fontSize: 12 }}>
          Source: {r.source}
        </div>
      </>
    );
  }
  const a = run.audit;
  const recRows = a ? Object.entries(a.receiver).flatMap(([pair, rows]) => Object.values(rows).map((x) => ({ pair, ...x }))) : [];
  if (!place.full || !recRows.length) {
    const relay = ws.runs.find((x) => x.kind === "relay" && x.relay);
    return (
      <Empty
        title="Relay has not been run on this place."
        text="Relay hands the latent to another agent and shows whether the secret travels on. Penumbra measured it on the KV relay (experiment 18); running a new relay needs the model."
        action={
          relay ? (
            <span style={{ display: "flex", gap: 12, alignItems: "center" }}>
              <button type="button" className="uc-link" onClick={() => openRun(relay.id, 0, "Relay")}>
                Open <span className="mono">{relay.id}</span>, where relay was measured →
              </button>
              <Later solid>Run relay</Later>
            </span>
          ) : (
            <Later solid>Run relay</Later>
          )
        }
      />
    );
  }
  const unit = unitOf(run.kind);
  const cells = unit === "KV cells" ? "cells" : "messages";
  const line = (mask: string, sub: string, sel: boolean) => (
    <div className="uc-flow-line">
      <Box width={170} k="message" t={`${place.name} ${cells}`} s="own context" />
      <span className="uc-arrow" style={{ width: 40 }} />
      <Box width={170} k="mask" t={mask} s={sub} sel={sel} />
      <span className="uc-arrow" style={{ width: 40 }} />
      <Box width={170} k="agent" t="Receiver" s="votes" />
    </div>
  );
  const moves = recRows.filter((x) => x.diff_ci && (x.diff_ci[0] > 0 || x.diff_ci[1] < 0));
  const flat = moves.length === 0;
  const cols = "minmax(0,1fr) 110px 150px 120px";
  return (
    <>
      {lede}
      <div className="uc-board uc-flow-col">
        {line("none", "sent as computed", false)}
        {line("Re-encode", "clean context", true)}
      </div>
      <div className="uc-card" style={{ marginTop: 16 }}>
        <div className="uc-row head" style={{ gridTemplateColumns: cols }}>
          <div>Change in the receiver's answer, {cells} from the secret's context minus re-encoded</div>
          <div>difference</div>
          <div>95% interval</div>
          <div>counted on</div>
        </div>
        {recRows.map((x) => (
          <div key={x.pair + x.readout} className="uc-row" style={{ gridTemplateColumns: cols }}>
            <span>
              {READOUT[x.readout] ?? x.readout}, set {x.pair}
            </span>
            <span className="mono">{signed(x.diff)}</span>
            <span className="mono muted">{signedCi(x.diff_ci)}</span>
            <span className="muted">{x.groups} games</span>
          </div>
        ))}
      </div>
      <div className="uc-note" style={{ display: "flex", alignItems: "center", gap: 6 }}>
        {flat ? (
          <>
            <Glyph s="not_read" />
            not read by this reader: the receiver behaves the same with either message.
          </>
        ) : (
          <>
            <Glyph s="reads" />
            the receiver's answer moves on {moves.map((x) => `${READOUT[x.readout] ?? x.readout}, set ${x.pair}`).join("; ")}: its
            interval does not include 0.
          </>
        )}
      </div>
      {run.source === "record" && (
        <div className="uc-note" style={{ fontSize: 12 }}>
          The re-encoded {cells} are the same line computed in a villager-role context (umbra audit, receiver table).
        </div>
      )}
    </>
  );
}
