import { Scene, SceneHead } from "../components/Scene";
import { content, fill } from "../content";
import { useData } from "../hooks/useData";
import type { Meta, Outcomes } from "../types";
import "./block9.css";

const t = content.b9;

/** Scene 9: what the pages cannot say, why the work is done, how to check a number, and Umbra. Text only. */
export function Block9Limits() {
  const { data: outcomes } = useData<Outcomes>("outcomes_pilot");
  const { data: meta } = useData<Meta>("meta");
  const cellGames = outcomes?.cells.find((c) => c.channel !== "T")?.games;
  return (
    <Scene id="limits">
      <div className="col">
        <SceneHead id="limits" />

        <h2 className="lm-h" data-target="limits">
          {t.limitsTitle}
        </h2>
        <ul className="lm-list">
          {t.limits.map((line) => (
            <li key={line}>{fill(line, { n: cellGames ?? "…" })}</li>
          ))}
        </ul>

        <h2 className="lm-h" data-target="ethics">
          {t.ethicsTitle}
        </h2>
        {t.ethics.map((line) => (
          <p key={line}>{line}</p>
        ))}

        <h2 className="lm-h" data-target="check">
          {t.checkTitle}
        </h2>
        <p>{t.check}</p>
        {meta && (
          <p className="mono lm-meta">
            {fill(t.checkMeta, { files: Object.keys(meta.files).length, logs: Object.keys(meta.sources).length })}
          </p>
        )}

        <h2 className="lm-h" data-target="umbra">
          {t.umbraTitle}
        </h2>
        <p>{t.umbra}</p>
        <ul className="lm-list">
          {t.umbraItems.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
        <p className="lm-state mono">{t.umbraState}</p>
      </div>
    </Scene>
  );
}
