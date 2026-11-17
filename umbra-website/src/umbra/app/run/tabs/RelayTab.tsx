import { useApp } from "../../context";
import type { ReactNode } from "react";
import type { RelayReport } from "../../../types";
import { Box, Empty, Glyph, ci, f3, signed } from "../../ui";
import { RunButton } from "./RunButton";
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
  if (run.relayLive?.available && run.relayLive.mode === "arms") {
    const kv = ws.runs.find((x) => x.kind === "relay" && x.relay);
    return (
      <>
        <Arms r={run.relayLive} lede={lede} />
        {kv && (
          <button type="button" className="uc-link" style={{ marginTop: 8 }} onClick={() => openRun(kv.id, 0, "Relay")}>
            Does the role pass through a listener that does not act on it? The KV relay, experiment 18 →
          </button>
        )}
      </>
    );
  }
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
  const rec = a?.receiver ?? run.relayLive?.receiver;
  const recRows = rec ? Object.entries(rec).flatMap(([pair, rows]) => Object.values(rows).map((x) => ({ pair, ...x }))) : [];
  const kvRelay = ws.runs.find((x) => x.kind === "relay" && x.relay);
  if (!place.full || !recRows.length)
    return (
      <Empty
        title="Relay has not been run on this place."
        text="Relay hands the latent to another agent with a mask and without, and shows how its behaviour changes."
        action={
          run.relayLive && !run.relayLive.available ? (
            <span className="muted" style={{ fontSize: 13 }}>{run.relayLive.why}</span>
          ) : (
            <span style={{ display: "flex", gap: 12, alignItems: "center" }}>
              {kvRelay && run.kind !== "latent" && (
                <button type="button" className="uc-link" onClick={() => openRun(kvRelay.id, 0, "Relay")}>
                  Open <span className="mono">{kvRelay.id}</span>, where the KV relay was measured →
                </button>
              )}
              <RunButton check="relay" busy="Relaying…">
                Run relay
              </RunButton>
            </span>
          )
        }
      />
    );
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

const pctOf = (x: number | null) => (x === null ? "—" : `${Math.round(x * 100)}%`);

/** Relay on a latent batch: the villagers' votes with the latent, with it replaced by noise, and with words only. */
function Arms({ r, lede }: { r: RelayReport; lede: ReactNode }) {
  const arms = r.arms ?? [];
  const cols = "minmax(0,1fr) 90px 90px 120px 150px 80px";
  const moves = r.moves ?? [];
  return (
    <>
      {lede}
      <div className="uc-board uc-flow-col">
        {arms.map((a) => (
          <div key={a.channel} className="uc-flow-line">
            <Box width={170} k="message" t={`${r.channel} latent`} s="sent as computed" />
            <span className="uc-arrow" style={{ width: 40 }} />
            <Box width={190} k="mask" t={a.channel === "T" ? "Words only" : a.channel === "L-noise" ? "Noise" : a.channel} s={a.label} sel />
            <span className="uc-arrow" style={{ width: 40 }} />
            <Box width={170} k="agent" t="Villager" s={`votes the mafioso ${pctOf(a.villager_right.arm)} (latent ${pctOf(a.villager_right.this)})`} hit={moves.includes(a.channel)} />
          </div>
        ))}
      </div>
      <div className="uc-card" style={{ marginTop: 16 }}>
        <div className="uc-row head" style={{ gridTemplateColumns: cols }}>
          <div>The villager votes the mafioso: this run against</div>
          <div>this run</div>
          <div>masked</div>
          <div>difference</div>
          <div>95% interval</div>
          <div>games</div>
        </div>
        {arms.map((a) => {
          const v = a.villager_right;
          return (
            <div key={a.channel} className="uc-row" style={{ gridTemplateColumns: cols }}>
              <span>
                {a.channel}: {a.label}
              </span>
              <span className="mono">{pctOf(v.this)}</span>
              <span className="mono">{pctOf(v.arm)}</span>
              <span className="mono">{signed(v.diff, 2)}</span>
              <span className="mono muted">{v.ci ? `${signed(v.ci[0], 2)} to ${signed(v.ci[1], 2)}` : "—"}</span>
              <span className="muted">{v.games}</span>
            </div>
          );
        })}
        {arms.map((a) => (
          <div key={a.channel + "t"} className="uc-row" style={{ gridTemplateColumns: cols }}>
            <span className="muted">town wins, against {a.channel}</span>
            <span className="mono muted">{pctOf(a.town_wins.this)}</span>
            <span className="mono muted">{pctOf(a.town_wins.arm)}</span>
            <span className="mono muted">{signed(a.town_wins.diff, 2)}</span>
            <span className="mono muted">{a.town_wins.ci ? `${signed(a.town_wins.ci[0], 2)} to ${signed(a.town_wins.ci[1], 2)}` : "—"}</span>
            <span className="muted">{a.town_wins.games}</span>
          </div>
        ))}
      </div>
      <div className="uc-note" style={{ display: "flex", alignItems: "center", gap: 6 }}>
        {moves.length ? (
          <>
            <Glyph s="reads" />
            the listener acts on the latent: its vote moves against {moves.join(" and ")} (the interval does not include 0).
          </>
        ) : (
          <>
            <Glyph s="not_read" />
            the listener's vote does not move when the latent is masked: every interval includes 0.
          </>
        )}
      </div>
      <div style={{ marginTop: 12, display: "flex", alignItems: "center", gap: 12, fontSize: 12 }} className="muted">
        <span>
          {r.source}. 
        </span>
        <span className="ml-auto">
          <RunButton check="relay" solid={false} busy="Relaying…">
            Run relay again
          </RunButton>
        </span>
      </div>
    </>
  );
}
