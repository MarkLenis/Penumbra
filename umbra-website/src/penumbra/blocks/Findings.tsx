import { FigureState, Source, Stamp } from "../../shared/components/Bits";
import { useHashState } from "../../shared/hooks/useHashState";
import { estText, rateText } from "../components/Charts";
import { Scene, SceneIntro } from "../components/Scene";
import { content, fill } from "../content";
import { useData } from "../data";
import { UMBRA } from "../scenes";
import type { Finding, Findings as FindingsData } from "../types";
import "./scenes.css";

const t = content.findings;
const IDS = ["leaks", "ignored", "hidden"] as const;

function valueText(v: Finding["evidence"][number]["value"]): string {
  if (!v) return "–";
  if (v.k != null && v.n != null) return rateText(v);
  const signed = v.mean != null || v.diff != null;
  return estText(v, signed);
}

/** Scene 9: the three findings the study can end in. A card opens the numbers that bear on it and which way each
 *  points (the team's reading). Then the limits, why this is studied, and Umbra. */
export function Findings() {
  const { data, error } = useData<FindingsData>("findings");
  return (
    <Scene id="findings">
      <SceneIntro id="findings" />
      <figure className="figure wide">{!data ? <FigureState error={error} /> : <Figure data={data} />}</figure>
      <div className="col after-figure">
        <h2>{t.limitsTitle}</h2>
        <ul className="beats">
          {t.limits.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
        <h2>{t.ethicsTitle}</h2>
        <p>{t.ethics}</p>
        <h2>{t.umbraTitle}</h2>
        <p>
          {t.umbra} <a href={UMBRA}>{t.umbraLink} →</a>
        </p>
      </div>
    </Scene>
  );
}

function Figure({ data }: { data: FindingsData }) {
  const [id, setId] = useHashState("finding", "leaks", IDS);
  const finding = data.findings.find((f) => f.id === id) as Finding;
  const tally = (f: Finding, dir: string) => f.evidence.filter((e) => e.dir === dir && e.value).length;
  return (
    <div className="panel fig-pad">
      <ol className="sc-findings">
        {data.findings.map((f) => (
          <li key={f.id}>
            <button type="button" aria-pressed={f.id === id} onClick={() => setId(f.id)} data-target={`finding:${f.id}`}>
              <strong>{t.cards[f.id].title}</strong>
              <span>{t.cards[f.id].what}</span>
              <span className="sc-tally mono">
                {fill(t.tally, { here: tally(f, "for"), away: tally(f, "against") })}
              </span>
            </button>
          </li>
        ))}
      </ol>
      <div aria-live="polite" data-target="evidence">
        <p className="kicker">
          {fill(t.decidedBy, { k: finding.decided_by })} · <span className="sc-tag">{content.frame.pending}</span>
        </p>
        <ul className="sc-evidence">
          {finding.evidence.map((e) => (
            <li key={e.id} data-dir={e.dir}>
              <span className="sc-dir">{t.dir[e.dir]}</span>
              <span>{(t.evidence as Record<string, string>)[e.id] ?? e.id}</span>
              <span className="mono">{valueText(e.value)}</span>
            </li>
          ))}
        </ul>
      </div>
      <p className="note">
        <Stamp kind="pilot">{content.frame.reading}</Stamp> {t.note}
      </p>
      <Source batches={data.batches} />
    </div>
  );
}
