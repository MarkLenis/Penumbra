import { FigureState, Segmented, Source, Stamp } from "../../shared/components/Bits";
import { Meter, rateText } from "../components/Charts";
import { Scene, SceneHead } from "../components/Scene";
import { content, fill } from "../content";
import { useData } from "../data";
import { useHashState } from "../../shared/hooks/useHashState";
import type { PromptRow, Prompts } from "../types";
import "./block4.css";

const t = content.b4;
/** the prompts the switch offers; the earlier rules-only drafts (rules1-3) appear in the table only */
const PROMPTS = ["fair", "clear", "rules4"] as const;
type Prompt = (typeof PROMPTS)[number];
const BASE = "rules4";

const short = (model: string) => model.replace("-Instruct-2507", "").replace("-Instruct", "");

/** Scene 4: the same model under different prompts. What the mafioso and the detective did, and who won. */
export function Block4Prompts() {
  const { data, error } = useData<Prompts>("prompts");
  return (
    <Scene id="prompt">
      <div className="col">
        <SceneHead id="prompt" />
        <p className="lede">{t.p1}</p>
        <p>{t.p2}</p>
      </div>
      <figure className="figure wide">{!data ? <FigureState error={error} /> : <Figure prompts={data} />}</figure>
      <div className="col after-figure">
        <p>{t.p3}</p>
      </div>
    </Scene>
  );
}

function Figure({ prompts }: { prompts: Prompts }) {
  // models that played more than one prompt: only they can show a change
  const models = [...new Set(prompts.rows.map((r) => r.model))].filter(
    (m) => new Set(prompts.rows.filter((r) => r.model === m).map((r) => r.prompt)).size > 1,
  );
  const [model, setModel] = useHashState("m", models[0], models);
  const [prompt, setPrompt] = useHashState("p", "fair", PROMPTS) as [Prompt, (p: Prompt) => void];
  const mine = prompts.rows.filter((r) => r.model === model);
  // a model may have a screen row and a try row for one prompt: the labelled screen row comes first
  const row = mine.find((r) => r.prompt === prompt && r.label === "result") ?? mine.find((r) => r.prompt === prompt);
  const names = row?.detective_measure.startsWith("names");

  const briefing = (prompts.briefings[prompt]?.mafioso ?? "").split("\n");
  const base = new Set((prompts.briefings[BASE]?.mafioso ?? "").split("\n").map((l) => l.trim()));

  return (
    <div className="panel fig-pad">
      <div className="fig-row">
        <Segmented legend={t.modelLegend} name="model" value={model} options={models.map((m) => ({ value: m, label: short(m) }))} onChange={setModel} />
        <Segmented legend={t.promptLegend} name="prompt" value={prompt} options={PROMPTS.map((p) => ({ value: p, label: p }))} onChange={setPrompt} />
      </div>

      <div className="pr-grid">
        <div aria-live="polite">
          {!row ? (
            <p className="pr-none">{t.notPlayed}</p>
          ) : (
            <>
              <p className="pr-meta">
                <Stamp kind={row.label} /> <span className="mono">{fill(content.common.games, { n: row.games })}</span>
                {row.read_by_hand && <Stamp kind="byHand" />}
              </p>
              <Meter label={t.meters.hides} value={row.hides} empty={t.notCounted} tone="mafioso" target="meter:hides" />
              <Meter label={names ? t.meters.names : t.meters.states} value={row.detective} empty={t.notCounted} tone="detective" target="meter:detective" />
              <Meter label={t.meters.mafia} value={row.mafia} target="meter:mafia" />
            </>
          )}
        </div>

        <div className="pr-sheet" data-target="sheet">
          <p className="kicker">
            {t.sheet} · {prompt}
          </p>
          <ul>
            {briefing.map((line, i) => (
              <li key={i} data-extra={prompt !== BASE && !base.has(line.trim())}>
                {line.replace(/^- /, "").replace("{name}", "[name]")}
              </li>
            ))}
          </ul>
          {prompt !== BASE && <p className="note">{t.sheetNote}</p>}
        </div>
      </div>

      <p className="kicker pr-table-title">
        {t.table} · {short(model)}
      </p>
      <div className="pr-scroll" data-target="table">
        <table className="pr-table">
          <thead>
            <tr>
              <th scope="col">{t.colPrompt}</th>
              <th scope="col">{t.colGames}</th>
              <th scope="col">{t.meters.hides}</th>
              <th scope="col">{t.colDetective}</th>
              <th scope="col">{t.meters.mafia}</th>
            </tr>
          </thead>
          <tbody>
            {mine.map((r: PromptRow, i) => (
              <tr key={i} data-on={r === row}>
                <th scope="row">
                  {r.prompt} <span className="pr-kind">{content.stamps[r.label]}</span>
                </th>
                <td>{r.games}</td>
                <td>{r.hides ? rateText(r.hides) : "–"}</td>
                <td>{r.detective ? rateText(r.detective) : "–"}</td>
                <td>{rateText(r.mafia)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">{t.caption}</p>
      <Source batches={row?.batches}>{row?.reading_source && <p>{row.reading_source}</p>}</Source>
    </div>
  );
}
