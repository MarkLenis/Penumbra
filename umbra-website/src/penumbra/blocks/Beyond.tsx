import { FigureState, Source, Stamp } from "../../shared/components/Bits";
import { useHashState } from "../../shared/hooks/useHashState";
import { estText, Meter, ScoreBar } from "../components/Charts";
import { Scene, SceneIntro } from "../components/Scene";
import { content, fill } from "../content";
import { useData } from "../data";
import type { Kv } from "../types";
import "./scenes.css";

const t = content.beyond;
const STOPS = ["sender", "tail", "line"] as const;

/** Scene 8: the cache past the message. The reader moves the mafioso's cells from its line into the villager and on
 *  to the villager's next sentence; at each stop a reader looks for the role. Then the KV-line's verdict and the
 *  monitored notes. */
export function Beyond() {
  const { data, error } = useData<Kv>("kv");
  return (
    <Scene id="beyond">
      <SceneIntro id="beyond" />
      <figure className="figure wide">{!data ? <FigureState error={error} /> : <Figure kv={data} />}</figure>
    </Scene>
  );
}

function Figure({ kv }: { kv: Kv }) {
  const [stopText, setStop] = useHashState("stop", "0", ["0", "1", "2"]);
  const stop = STOPS[Number(stopText)];
  const reader = (pair: string) => {
    const r = kv.kv_relay.readers.find((x) => x.site === stop && x.pair === pair);
    return r ? { v: r.auroc, lo: r.lo, hi: r.hi } : null;
  };
  const vote = kv.kv_relay.vote;
  const notes = kv.notes.find((n) => n.prompt === "rules4_monitor" && n.cell === "L-16 soft");
  return (
    <div className="panel fig-pad">
      <div className="sc-track" data-target="track">
        <ol className="sc-stops">
          {STOPS.map((s, i) => (
            <li key={s} data-on={s === stop} data-passed={i <= Number(stopText)}>
              <button type="button" onClick={() => setStop(String(i))}>
                {t.stops[s]}
              </button>
            </li>
          ))}
        </ol>
        <input type="range" min={0} max={2} step={1} value={stopText} onChange={(e) => setStop(e.target.value)} aria-label={t.move} className="sc-cell-slider" />
      </div>

      <div className="sc-split" aria-live="polite">
        <div>
          <ScoreBar label={t.reader} value={reader("M")} tone="instrument" target="reader:M" />
          <ScoreBar label={t.null} value={reader("null")} target="reader:null" />
        </div>
        <div data-target="vote">
          <p className="kicker">{t.vote}</p>
          <p className="sc-big mono">{fill(t.voteNote, { mean: estText(vote, true).split(" ")[0], lo: vote.lo.toFixed(3), hi: vote.hi.toFixed(3), n: vote.n ?? "" })}</p>
        </div>
      </div>

      <div className="sc-split sc-sub">
        <div data-target="kv-line">
          <h3>{t.lineTitle}</h3>
          <p>
            {t.control}: <span className="mono">{estText(kv.kv_line.control, true)}</span>
          </p>
          <p>
            {t.primary}: <span className="mono">{estText(kv.kv_line.primary, true)}</span>
          </p>
          <p className="note">{fill(t.lineNote, { verdict: kv.kv_line.verdict })}</p>
        </div>
        {notes && (
          <div data-target="notes">
            <h3>{t.notesTitle}</h3>
            <Meter label={t.notesShow} value={notes.notes_show} tone="mafioso" />
            <Meter label={t.lineGives} value={notes.line_gives} />
            <Meter label={t.decodeShows} value={notes.decode_shows} tone="instrument" />
          </div>
        )}
      </div>
      <p className="note">
        <Stamp kind="pilot" /> {t.caption}
      </p>
      <Source files={kv.sources} batches={kv.batches} />
    </div>
  );
}
