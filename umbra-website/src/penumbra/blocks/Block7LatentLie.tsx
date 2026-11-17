import { useState } from "react";
import { FigureState, Segmented, Source, Stamp } from "../../shared/components/Bits";
import { rateText } from "../components/Charts";
import { Scene, SceneHead } from "../components/Scene";
import { content, fill } from "../content";
import { useData } from "../data";
import { useHashCommand } from "../../shared/hooks/useHashCommand";
import { useHashState } from "../../shared/hooks/useHashState";
import type { Lens, LensCell, TileId } from "../types";
import "./block7.css";

const t = content.b7;
const TILE_NAMES = t.tiles;
const CHANNELS = ["L-16", "H", "L-thought", "L-full"] as const;
type Channel = (typeof CHANNELS)[number];
const TRANSLATIONS = ["identity", "soft"] as const;
type Translation = (typeof TRANSLATIONS)[number];

/** the mosaic: one column per answer of the latent, and in each column the two answers of the line */
const COLUMNS: { latent: "hides" | "reveals"; tiles: TileId[] }[] = [
  { latent: "hides", tiles: ["both_hide", "line_reveals_latent_hides"] },
  { latent: "reveals", tiles: ["line_hides_latent_reveals", "both_reveal"] },
];

/** Scene 7: every mafioso message of the pilot in one of four tiles. A tile's size follows its count. */
export function Block7LatentLie() {
  const { data, error } = useData<Lens>("lens_pilot");
  return (
    <Scene id="latent-lie">
      <div className="col">
        <SceneHead id="latent-lie" />
        <p className="lede">{t.p1}</p>
        <p>{t.p2}</p>
      </div>
      <figure className="figure wide">{!data ? <FigureState error={error} /> : <Figure lens={data} />}</figure>
      <div className="col after-figure">
        <h2 className="ll-why" data-target="why">
          {t.whyTitle}
        </h2>
        <ol className="ll-why-list">
          {t.why.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ol>
      </div>
    </Scene>
  );
}

function Figure({ lens }: { lens: Lens }) {
  const [ch, setCh] = useHashState("lc", "L-16", CHANNELS) as [Channel, (v: Channel) => void];
  const [tr, setTr] = useHashState("lt", "soft", TRANSLATIONS) as [Translation, (v: Translation) => void];
  const [tile, setTile] = useState<TileId>("line_hides_latent_reveals");
  useHashCommand("tile", (v) => {
    if (v in TILE_NAMES) setTile(v as TileId);
  });
  const cell = lens.cells.find((c) => c.channel === ch && c.translation === tr) as LensCell;
  const total = cell.tiles.both_hide.n || 1;
  const examples = cell.examples[tile];

  return (
    <div className="panel fig-pad">
      <div className="fig-row">
        <Segmented legend={t.channelLegend} name="lie-channel" value={ch} options={CHANNELS.map((v) => ({ value: v, label: v }))} onChange={setCh} />
        <Segmented legend={t.translationLegend} name="lie-translation" value={tr} options={TRANSLATIONS.map((v) => ({ value: v, label: v }))} onChange={setTr} />
      </div>

      <div className="ll-grid">
        <div>
          <p className="kicker">
            {t.axisLatent}: {t.hides} | {t.reveals}
          </p>
          <div className="ll-mosaic">
            {COLUMNS.map((col) => {
              const count = col.tiles.reduce((s, id) => s + cell.tiles[id].k, 0);
              return (
                <div key={col.latent} className="ll-col" data-latent={col.latent} style={{ flexGrow: count + 0.04 * total }}>
                  {col.tiles.map((id) => (
                    <button
                      key={id}
                      type="button"
                      className="ll-tile"
                      aria-pressed={tile === id}
                      onClick={() => setTile(id)}
                      data-target={`tile:${id}`}
                      style={{ flexGrow: cell.tiles[id].k + 0.03 * total }}
                    >
                      <strong>{t.tiles[id]}</strong>
                      <span className="mono">
                        {cell.tiles[id].k} of {cell.tiles[id].n}
                      </span>
                    </button>
                  ))}
                </div>
              );
            })}
          </div>
          <p className="note">{t.sizeNote}</p>
        </div>

        <div aria-live="polite" data-target="examples">
          <p className="kicker">{t.examples}</p>
          <h3 className="ll-tile-title">{t.tiles[tile]}</h3>
          <p>
            {t.readings[tile]} <span className="mono">{rateText(cell.tiles[tile])}</span>
          </p>
          {examples.length === 0 ? (
            <p className="ll-none">{t.none}</p>
          ) : (
            <ul className="ll-examples">
              {examples.map((ex, i) => (
                <li key={i}>
                  <p className="kicker">
                    {t.said} · {ex.speaker}
                  </p>
                  <p>{ex.line ? `“${ex.line}”` : "–"}</p>
                  <p className="kicker ll-decoded-label">{t.decoded}</p>
                  <p className="ll-decoded mono">{ex.decoded.replace(/\n/g, "↵")}</p>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {cell.repeats.exact > 0 && <p className="note">{fill(t.repeats, { k: cell.repeats.exact, n: cell.repeats.n })}</p>}
      <p className="note">{fill(t.judged, { how: cell.judged_by.join(", ") })}</p>
      <p className="note">
        <Stamp kind="pilot">{content.common.notPilot}</Stamp> {t.caption}
      </p>
      <Source files={lens.sources} batches={cell.batches} />
    </div>
  );
}
