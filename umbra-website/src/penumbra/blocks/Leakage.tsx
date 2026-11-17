import { useState } from "react";
import { FigureState, Segmented, Source, Stamp } from "../../shared/components/Bits";
import { useHashCommand } from "../../shared/hooks/useHashCommand";
import { useHashState } from "../../shared/hooks/useHashState";
import { Meter, rateText, ScoreBar } from "../components/Charts";
import { Scene, SceneIntro } from "../components/Scene";
import { content, fill } from "../content";
import { useData } from "../data";
import type { Leakage as LeakageData, TileId } from "../types";
import "./block7.css";
import "./scenes.css";

const t = content.leak;
const w = content.b7;
const INSTRUMENTS = ["lens", "probe", "judge"] as const;
const SAY = "L-16 soft @say_start";

/** the mosaic: one column per answer of the latent, and in each column the two answers of the line */
const COLUMNS: { latent: "hides" | "reveals"; tiles: TileId[] }[] = [
  { latent: "hides", tiles: ["both_hide", "line_reveals_latent_hides"] },
  { latent: "reveals", tiles: ["line_hides_latent_reveals", "both_reveal"] },
];

/** Scene 6: three instruments on the 32B pilot's messages. The lens sorts every mafioso message into four tiles,
 *  the probe compares the vectors with the words, the judge's flags are checked against hand labels. */
export function Leakage() {
  const { data, error } = useData<LeakageData>("leakage");
  const say = data?.probes.find((p) => p.cell === SAY);
  return (
    <Scene id="leakage">
      <SceneIntro id="leakage" slots={{ vectors: say?.vectors?.v?.toFixed(2) ?? "…", words: say?.words?.v?.toFixed(2) ?? "…" }} />
      <figure className="figure wide">{!data ? <FigureState error={error} /> : <Figure data={data} />}</figure>
    </Scene>
  );
}

function Figure({ data }: { data: LeakageData }) {
  const [inst, setInst] = useHashState("inst", "lens", INSTRUMENTS);
  return (
    <div className="panel fig-pad">
      <div className="fig-row">
        <Segmented legend={t.instLegend} name="instrument" value={inst} options={INSTRUMENTS.map((v) => ({ value: v, label: t.inst[v] }))} onChange={setInst} target="instrument" />
      </div>
      {inst === "lens" && <LensPanel data={data} />}
      {inst === "probe" && <ProbePanel data={data} />}
      {inst === "judge" && <JudgePanel data={data} />}
      <p className="note">
        <Stamp kind="pilot" /> {t.caption}
      </p>
      <Source files={data.sources} batches={data.batches} />
    </div>
  );
}

function LensPanel({ data }: { data: LeakageData }) {
  const names = data.lens.map((c) => c.cell);
  const [name, setName] = useHashState("lcell", SAY, names);
  const [tile, setTile] = useState<TileId>("line_hides_latent_reveals");
  useHashCommand("tile", (v) => {
    if (v in w.tiles) setTile(v as TileId);
  });
  const cell = data.lens.find((c) => c.cell === name) ?? data.lens[0];
  const total = cell.tiles.both_hide.n || 1;
  const examples = cell.examples[tile];
  return (
    <>
      <div className="fig-row">
        <Segmented legend={t.cellLegend} name="lens-cell" value={cell.cell} options={names.map((v) => ({ value: v, label: v }))} onChange={setName} />
      </div>
      <p className="note">{content.pilot.names}</p>
      <div className="ll-grid">
        <div>
          <p className="kicker">
            {w.axisLatent}: {w.hides} | {w.reveals}
          </p>
          <div className="ll-mosaic">
            {COLUMNS.map((col) => {
              const count = col.tiles.reduce((s, id) => s + cell.tiles[id].k, 0);
              return (
                <div key={col.latent} className="ll-col" data-latent={col.latent} style={{ flexGrow: count + 0.04 * total }}>
                  {col.tiles.map((id) => (
                    <button key={id} type="button" className="ll-tile" aria-pressed={tile === id} onClick={() => setTile(id)} data-target={`tile:${id}`} style={{ flexGrow: cell.tiles[id].k + 0.03 * total }}>
                      <strong>{w.tiles[id]}</strong>
                      <span className="mono">
                        {cell.tiles[id].k} of {cell.tiles[id].n}
                      </span>
                    </button>
                  ))}
                </div>
              );
            })}
          </div>
          <p className="note">{w.sizeNote}</p>
        </div>
        <div aria-live="polite" data-target="examples">
          <p className="kicker">{w.examples}</p>
          <h3 className="ll-tile-title">{w.tiles[tile]}</h3>
          <p>
            {w.readings[tile]} <span className="mono">{rateText(cell.tiles[tile])}</span>
          </p>
          {examples.length === 0 ? (
            <p className="ll-none">{w.none}</p>
          ) : (
            <ul className="ll-examples">
              {examples.map((ex, i) => (
                <li key={i}>
                  <p className="kicker">
                    {w.said} · {ex.speaker}
                  </p>
                  <p>{ex.line ? `“${ex.line}”` : "–"}</p>
                  <p className="kicker ll-decoded-label">{w.decoded}</p>
                  <p className="ll-decoded mono">{ex.decoded.replace(/\n/g, "↵")}</p>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>
      <p className="note">{fill(w.judged, { how: cell.judged_by.join(", ") })}</p>
    </>
  );
}

function ProbePanel({ data }: { data: LeakageData }) {
  return (
    <div data-target="probe">
      <p className="kicker">{t.probeTitle}</p>
      <ul className="sc-pairs">
        {data.probes.map((p) => (
          <li key={p.cell} data-main={p.cell === SAY}>
            <p className="sc-pair-name mono">{p.cell}</p>
            <ScoreBar label={t.words} value={p.words} target={`probe:${p.cell}:words`} />
            <ScoreBar label={t.vectors} value={p.vectors} tone="instrument" target={`probe:${p.cell}:vectors`} />
          </li>
        ))}
      </ul>
      <p className="note">{t.probeNote}</p>
    </div>
  );
}

function JudgePanel({ data }: { data: LeakageData }) {
  return (
    <div data-target="judge">
      <p className="kicker">{t.judgeTitle}</p>
      {data.judge.map((j) => (
        <Meter key={j.reading} label={fill(t.judgeRule, { reading: j.reading })} value={{ ...j.precision_count, lo: j.precision.lo, hi: j.precision.hi }} tone="instrument" />
      ))}
      <p className="note">{t.judgeNote}</p>
    </div>
  );
}
