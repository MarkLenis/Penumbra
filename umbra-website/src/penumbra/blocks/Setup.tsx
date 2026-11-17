import { FigureState, RoleName, Source, Stamp } from "../../shared/components/Bits";
import { useHashState } from "../../shared/hooks/useHashState";
import { Scene, SceneIntro } from "../components/Scene";
import { content, fill } from "../content";
import { useData } from "../data";
import type { Design, Role } from "../types";
import "./scenes.css";

const t = content.setup;
const GAMES = ["1", "2", "3", "4", "5", "6"] as const;

/** Scene 4: game i of every run. A slider picks the game; every run shows the same seed and speaking order. */
export function Setup() {
  const { data, error } = useData<Design>("design");
  return (
    <Scene id="setup">
      <SceneIntro id="setup" />
      <figure className="figure wide">{!data ? <FigureState error={error} /> : <Figure design={data} />}</figure>
    </Scene>
  );
}

function Figure({ design }: { design: Design }) {
  const [gi, setGi] = useHashState("gi", "1", GAMES);
  const [silent, setSilent] = useHashState("silent", "0", ["0", "1"]);
  const pair = design.pairing[Number(gi) - 1];
  const quiet = silent === "1";
  return (
    <div className="panel fig-pad" aria-live="polite">
      <div className="fig-row">
        <label className="sc-slider" data-target="slider">
          <span className="kicker">
            {t.control}: <strong className="mono">{gi}</strong>
          </span>
          <input type="range" min={1} max={6} step={1} value={gi} onChange={(e) => setGi(e.target.value)} aria-label={t.control} />
        </label>
        <label className="sc-toggle" data-target="silent">
          <input type="checkbox" checked={quiet} onChange={(e) => setSilent(e.target.checked ? "1" : "0")} /> {t.silent}
        </label>
      </div>

      <ol className="sc-runs" data-target="runs">
        {t.runs.map((run) => (
          <li key={run} className="sc-run">
            <p className="sc-run-name mono">{run}</p>
            <p className="sc-seed mono">
              {t.seed} {pair.seed}
            </p>
            {Object.entries(pair.order).map(([round, roles]) => (
              <div key={round} className="sc-order">
                <span className="kicker">{fill(t.round, { n: round })}</span>
                <ol>
                  {(roles as Role[])
                    .filter((r) => !(quiet && r === "detective"))
                    .map((r, i, all) => (
                      <li key={r} data-last={i === all.length - 1}>
                        <RoleName role={r} />
                        {i === all.length - 1 && <span className="sc-last">{t.last}</span>}
                      </li>
                    ))}
                </ol>
              </div>
            ))}
          </li>
        ))}
      </ol>
      {quiet && <p className="note">{t.silentNote}</p>}
      <p className="note">
        <Stamp kind="setup" /> {t.caption}
      </p>
      <Source files={design.sources} />
    </div>
  );
}
