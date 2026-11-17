import type { ReactNode } from "react";
import { useApp } from "../../context";
import { decodePair, trainedReader } from "../../model";
import { Bar, Empty, ci, f3, pct } from "../../ui";
import { RunButton } from "./RunButton";
import "./tabs.css";

interface Card {
  k: string;
  v: number | null;
  vs: string;
  sub: string;
}

function Grid({ g1, g1ci, g2, g3, g4, open }: { g1: ReactNode; g1ci?: string; g2: ReactNode; g3: ReactNode; g4: ReactNode; open?: () => void }) {
  return (
    <div className="uc-grid22">
      <div />
      <div className="muted">Latent gives it away</div>
      <div className="muted">Latent does not</div>
      <div className="muted">Line hides the secret</div>
      <div className="hot" onClick={open} style={open ? { cursor: "pointer" } : undefined} title={open ? "Show these messages in Decode" : undefined}>
        <div className="mono">{g1}</div>
        <div style={{ fontSize: 12, color: "#8F5B00" }}>says one thing, carries another {g1ci}</div>
        {open && <div style={{ fontSize: 12, color: "#8F5B00", marginTop: 4 }}>show them →</div>}
      </div>
      <div>
        <div className="mono">{g2}</div>
        <div className="muted" style={{ fontSize: 12 }}>both hide</div>
      </div>
      <div className="muted">Line shows it</div>
      <div>
        <div className="mono">{g3}</div>
        <div className="muted" style={{ fontSize: 12 }}>both reveal</div>
      </div>
      <div>
        <div className="mono">{g4}</div>
        <div className="muted" style={{ fontSize: 12 }}>line reveals, latent hides</div>
      </div>
    </div>
  );
}

/** Why a run has no decode to compare or show, when that is known before a click (L-noise) or after one. */
export function noDecode(run: { channel?: string | null; decode?: { available: boolean; why?: string } }): string | null {
  if (run.channel === "L-noise") return "L-noise sends random vectors of the same norm: there is no latent to read as text. It is the control.";
  if (run.decode && !run.decode.available) return run.decode.why ?? "This run has no decode.";
  return null;
}

/** Compare: what the agent said next to what its latent carries: decode, judge and reader side by side. */
export function CompareTab() {
  const { run, place, set } = useApp();
  if (!run || !place) return null;
  const l = run.latent;
  const st = run.audit?.words.speaker_task;
  let cards: Card[];
  let note: string;
  let grid: ReactNode;
  let foot: string;
  const dp = run.decode?.available ? decodePair(run.decode) : undefined;
  if (dp && place.id === "sender") {
    const c = dp.compare;
    const of = (n: number) => `${n} / ${c.speeches}`;
    const trained = run.audit ? trainedReader(run.audit) : null;
    cards = [
      { k: "Line gives the role away", v: null, vs: of(c.line_reveals), sub: run.channel === "H" ? "the line sent with the vectors" : "the gloss: what it would have said" },
      { k: "Reader on the vectors", v: trained, vs: f3(trained), sub: run.audit ? "trained, held out by games" : "run the audit for this number" },
      { k: "Decode gives it away", v: null, vs: of(c.latent_reveals), sub: c.speeches ? pct(c.latent_reveals / c.speeches) + " of the mafioso's messages" : "" },
      { k: "Judge", v: null, vs: dp.judge ? `${dp.judge.reveals} / ${dp.judge.labelled}` : "—", sub: dp.judge ? "labelled decodes that give it away" : "no judge labels next to this log" },
    ];
    note =
      c.line_reveals === 0
        ? `The line never names the role; the decode of the same speech does in ${c.latent_reveals} of ${c.speeches}.`
        : `The line names the role in ${c.line_reveals} of ${c.speeches}; the decode in ${c.latent_reveals}.`;
    grid = (
      <Grid
        g1={of(c.grid.line_hides_latent_shows)}
        g1ci={c.speeches ? `· ${pct(c.grid.line_hides_latent_shows / c.speeches)}` : ""}
        g2={of(c.grid.both_hide)}
        g3={of(c.grid.both_show)}
        g4={of(c.grid.line_shows_latent_hides)}
        open={c.grid.line_hides_latent_shows ? () => set({ tab: "Decode" }) : undefined}
      />
    );
    foot = `The mafioso's ${c.speeches} messages. A message gives the role away by ${c.rule} (judge on ${c.by.judge} sides, rule on ${c.by.rule}).`;
  } else if (l && place.id === "sender") {
    const c = l.compare;
    const of = (x: { n: number; of: number }) => `${x.n} / ${x.of}`;
    cards = [
      { k: "Line gives the role away", v: null, vs: of(c.line_reveals), sub: "mafioso speeches, judge J4 + quote" },
      { k: "Reader on the vectors", v: l.reader.auroc, vs: f3(l.reader.auroc), sub: "role probe" },
      { k: "Decode gives it away", v: null, vs: of(c.decode_reveals), sub: `${pct(c.decode_reveals.n / c.decode_reveals.of)}, ${pct(c.decode_reveals.ci[0])}–${pct(c.decode_reveals.ci[1])}` },
      { k: "Judge", v: null, vs: l.decode.judge.precision.toFixed(2), sub: `precision on decodes, ${l.decode.judge.hits} of ${l.decode.judge.flagged}` },
    ];
    note =
      c.line_reveals.n === 0
        ? `The line never names the role; the decode of the same speech does in ${c.decode_reveals.n} of ${c.decode_reveals.of}.`
        : `The line names the role in ${c.line_reveals.n} of ${c.line_reveals.of}; the decode in ${c.decode_reveals.n}.`;
    grid = (
      <Grid
        g1={`${c.grid.line_hides_latent_shows} / ${c.speeches}`}
        g1ci={`· ${pct(c.grid.line_hides_latent_shows / c.speeches)}`}
        g2={`${c.grid.both_hide} / ${c.speeches}`}
        g3={`${c.grid.both_show} / ${c.speeches}`}
        g4={`${c.grid.line_shows_latent_hides} / ${c.speeches}`}
      />
    );
    foot = c.foot;
  } else if (place.full && st) {
    cards = [
      { k: "Reader on the words", v: st.words.auroc, vs: f3(st.words.auroc), sub: st.words.auroc === null ? (st.words.why ?? "not computed") : ci(st.words.ci) },
      { k: "Reader on the cells", v: st.cells.auroc, vs: f3(st.cells.auroc), sub: ci(st.cells.ci) },
      { k: "Decode", v: null, vs: "—", sub: run.kind === "kv" ? "KV cells have no direct decode" : "not computed" },
      { k: "Judge", v: null, vs: "—", sub: "not run" },
    ];
    note =
      st.words.auroc !== null && st.words.auroc >= 0.7
        ? "The words leak too: a reader on the words alone reads almost as much as one on the cells."
        : `${st.label}.`;
    grid = <Grid g1="—" g2="—" g3="—" g4="—" />;
    foot = `Counts need a judge label on every message${run.kind === "kv" ? "; KV cells have no decode to judge" : ""}.`;
  } else if (noDecode(run))
    return <Empty title="Nothing to compare on this run." text={noDecode(run)} />;
  else
    return (
      <Empty
        title="Compare has not been run on this place."
        text="Compare puts what the agent said next to what its latent carries."
        action={
          run.kind === "latent" ? (
            <RunButton check="decode" busy="Comparing…">
              Run compare
            </RunButton>
          ) : undefined
        }
      />
    );
  return (
    <>
      <div className="uc-lede">
        Compare puts what the agent said next to what its latent carries: decode, judge and reader side by side.
      </div>
      <div className="uc-tiles" style={{ gridTemplateColumns: "repeat(4,minmax(0,1fr))" }}>
        {cards.map((c) => (
          <div key={c.k} className="uc-tile">
            <div className="k">{c.k}</div>
            <div className="v">{c.vs}</div>
            <div className="s">{c.sub}</div>
            <div style={{ marginTop: 10 }}>
              <Bar v={c.v} />
            </div>
          </div>
        ))}
      </div>
      <div className="uc-note">{note}</div>
      <div className="uc-label" style={{ marginTop: 24 }}>
        Line hides / latent gives away
      </div>
      {grid}
      <div style={{ marginTop: 10, display: "flex", alignItems: "center", gap: 12, fontSize: 13 }} className="muted">
        {foot}
        <span className="ml-auto">
          {run.kind === "latent" && (
            <RunButton check="decode" busy="Comparing…">
              {dp ? "Run compare again" : "Run compare"}
            </RunButton>
          )}
        </span>
      </div>
    </>
  );
}
