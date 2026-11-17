import { useState } from "react";
import { FigureState, Source } from "../../shared/components/Bits";
import { useHashState } from "../../shared/hooks/useHashState";
import { Meter } from "../components/Charts";
import { Scene, SceneIntro } from "../components/Scene";
import { content, fill } from "../content";
import { useData } from "../data";
import type { CheckpointRun, DesignRun, MainCheckpoint } from "../types";
import { Stage } from "./Block1Game";
import "./scenes.css";

const t = content.study;
const CRITERIA = content.scenes.study.beats;

/** The name of a planned run, as the checkpoint's cells write it: "L-16 soft @say_start silent". */
function cellOf(r: DesignRun): string {
  const base = r.channel === "T" ? "T" : `${r.channel} ${r.latent_translation ?? "identity"}${r.latent_from ? ` @${r.latent_from}` : ""}`;
  return base + (r.silent_detective ? " silent" : "");
}

/** Scene 7: the nine runs of the main batch, filled to the checkpoint. A run opens its checkpoint numbers and one of
 *  its games to step through; the criteria wait for the whole batch. */
export function Study() {
  const { data, error } = useData<MainCheckpoint>("main_checkpoint");
  return (
    <Scene id="study">
      <SceneIntro id="study" slots={{ played: data?.played ?? "…", planned: data ? data.plan.games.toLocaleString("en") : "…" }} />
      <figure className="figure wide">{!data ? <FigureState error={error} /> : <Figure main={data} />}</figure>
    </Scene>
  );
}

function Figure({ main }: { main: MainCheckpoint }) {
  const names = main.plan.runs.map(cellOf);
  const [name, setName] = useHashState("run", names[0], names);
  const run = main.runs?.find((r) => r.cell === name) ?? null;
  return (
    <div className="panel fig-pad">
      <p className="kicker">{t.pickRun}</p>
      <ol className="sc-rack" data-target="runs">
        {main.plan.runs.map((r) => {
          const cell = cellOf(r);
          const played = main.runs?.find((x) => x.cell === cell)?.games ?? 0;
          return (
            <li key={cell}>
              <button type="button" aria-pressed={cell === name} onClick={() => setName(cell)} data-target={`run:${cell}`}>
                <span className="mono">{cell.replace(" silent", "")}</span>
                {r.silent_detective && <span className="sc-tag">{t.silent}</span>}
                <span className="sc-progress" role="presentation">
                  <span style={{ width: `${(played / r.n) * 100}%` }} />
                </span>
                <span className="sc-count mono">{fill(t.planned, { played, n: r.n })}</span>
              </button>
            </li>
          );
        })}
      </ol>
      <p className="note">{content.pilot.names}</p>
      {run ? <RunPanel run={run} key={run.cell} /> : <p className="note">{t.noData}</p>}
      <div className="sc-criteria" data-target="criteria">
        <p className="kicker">{t.criteria}</p>
        <ul>
          {CRITERIA.map((c) => (
            <li key={c}>
              {c}
            </li>
          ))}
        </ul>
        <table className="sc-read" data-target="read">
          <caption className="kicker">{t.readTitle}</caption>
          <tbody>
            {t.read.map(([when, finding]) => (
              <tr key={when}>
                <th scope="row">{when}</th>
                <td>{finding}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="note">{t.readNote}</p>
      </div>
      <p className="note">
        {t.caption}
      </p>
      <Source files={main.sources} batches={main.batches} />
    </div>
  );
}

function RunPanel({ run }: { run: CheckpointRun }) {
  const [step, setStep] = useState(0);
  return (
    <div className="sc-run-panel" aria-live="polite">
      <div className="sc-split">
        <Meter label={t.villager} value={run.villager} mark={0.5} tone="instrument" target="bar:villager" />
        <Meter label={t.mafia} value={run.mafia} target="bar:mafia" />
      </div>
      <p className="note">{t.countsNote}</p>
      {run.cell === "L-noise soft @say_start silent" && (
        <p className="sc-warn" data-target="anomaly">
          {t.anomaly}
        </p>
      )}
      {run.game && (
        <div data-target="game">
          <p className="kicker">
            {t.game} · <code>{run.game.game_id}</code>
          </p>
          <Stage game={run.game} step={step} setStep={(n) => setStep(Math.min(12, Math.max(0, n)))} />
        </div>
      )}
    </div>
  );
}
