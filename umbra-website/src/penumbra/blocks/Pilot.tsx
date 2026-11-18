import { FigureState, Segmented, Source } from "../../shared/components/Bits";
import { useHashState } from "../../shared/hooks/useHashState";
import { Meter } from "../components/Charts";
import { Scene, SceneIntro } from "../components/Scene";
import { content, fill } from "../content";
import { useData } from "../data";
import type { Pilot32 } from "../types";
import "./scenes.css";

const t = content.pilot;
const CHANNELS = ["L-16", "H"] as const;
const FROM = [
  { id: "prompt", label: t.rowPrompt, suffix: "" },
  { id: "say", label: t.rowSay, suffix: " @say_start" },
] as const;
const TR = [
  { id: "soft", label: t.colSoft },
  { id: "hard", label: t.colHard },
] as const;
const CELLS = ["L-16 soft", "L-16 soft @say_start", "L-16 hard @say_start", "H soft", "H soft @say_start"] as const;
const points = (v: number) => `${v > 0 ? "+" : ""}${Math.round(v * 100)}`;

/** Scene 5: the 32B pilot. A 2 x 2 of where the vectors come from and how they are translated; the villager's vote in
 *  the picked cell next to T and L-noise. */
export function Pilot() {
  const { data, error } = useData<Pilot32>("pilot_32b");
  const leak = data?.cells.find((c) => c.cell === "L-16 soft");
  return (
    <Scene id="pilot">
      <SceneIntro id="pilot" slots={{ k: leak?.villager.k ?? "…", n: leak?.villager.n ?? "…" }} />
      <figure className="figure wide">{!data ? <FigureState error={error} /> : <Figure pilot={data} />}</figure>
    </Scene>
  );
}

function Figure({ pilot }: { pilot: Pilot32 }) {
  const [ch, setCh] = useHashState("pch", "L-16", CHANNELS);
  const [cellName, setCell] = useHashState("cell", "L-16 soft @say_start", CELLS);
  const cell = (name: string) => pilot.cells.find((c) => c.cell === name);
  const picked = cell(cellName);
  const text = cell("T engine");
  const noise = cell("L-noise soft @say_start");
  const contrast = pilot.contrasts.find((c) => c.a === cellName && c.b === "T engine");
  const pickChannel = (v: string) => {
    setCh(v);
    if (!cellName.startsWith(v)) setCell(`${v} soft @say_start`);
  };

  return (
    <div className="panel fig-pad">
      <div className="fig-row">
        <Segmented legend={t.channelLegend} name="pilot-channel" value={ch} options={CHANNELS.map((v) => ({ value: v, label: v }))} onChange={pickChannel} />
      </div>
      <div className="sc-split">
        <div>
          <p className="kicker">{t.gridTitle}</p>
          <table className="sc-grid" data-target="grid">
            <thead>
              <tr>
                <th />
                {TR.map((c) => (
                  <th key={c.id} scope="col">
                    {c.label}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {FROM.map((row) => (
                <tr key={row.id}>
                  <th scope="row">{row.id === "prompt" && ch === "H" ? t.rowAfter : row.label}</th>
                  {TR.map((col) => {
                    const name = `${ch} ${col.id}${row.suffix}`;
                    const c = cell(name);
                    return (
                      <td key={col.id}>
                        {c ? (
                          <button type="button" aria-pressed={name === cellName} onClick={() => setCell(name)} data-target={`cell:${name}`}>
                            <span className="mono">
                              {c.villager.k}/{c.villager.n}
                            </span>
                          </button>
                        ) : (
                          <span className="sc-empty">{t.notPlayed}</span>
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note">{t.names}</p>
        </div>
        <div aria-live="polite">
          <p className="kicker">{t.barsTitle}</p>
          {text && <Meter label={t.text} value={text.villager} mark={0.5} target="bar:text" />}
          {picked && <Meter label={picked.cell} value={picked.villager} mark={0.5} tone="instrument" target="bar:cell" />}
          {noise && <Meter label={t.noise} value={noise.villager} mark={0.5} target="bar:noise" />}
          <p className="note">{t.guess}</p>
          {contrast && (
            <p className="fg-contrast" data-target="contrast">
              {fill(t.contrast, { a: contrast.a, b: "T", diff: points(contrast.diff), lo: points(contrast.lo), hi: points(contrast.hi) })}
            </p>
          )}
        </div>
      </div>
      <p className="note">
        {t.caption}
      </p>
      <Source files={pilot.sources} batches={pilot.batches} />
    </div>
  );
}
