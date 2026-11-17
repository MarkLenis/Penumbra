import { FigureState, RoleName, Source, Stamp } from "../../shared/components/Bits";
import { Scene, SceneHead } from "../components/Scene";
import { content, fill } from "../content";
import { useData } from "../data";
import { useHashState } from "../../shared/hooks/useHashState";
import type { Design, DesignRun } from "../types";
import "./block8.css";

const t = content.b8;
type CardId = keyof typeof t.cards;
const GAMES = ["1", "2", "3", "4", "5", "6"] as const;

function runLabel(r: DesignRun): string {
  const parts = [r.channel];
  if (r.latent_translation) parts.push(r.latent_translation);
  if (r.latent_from) parts.push(`@${r.latent_from}`);
  return parts.join(" ");
}

/** "2 x 300 games" for the runs of one condition in one config, or that it is not in the config. */
function Runs({ runs }: { runs: DesignRun[] }) {
  if (!runs.length) return <span className="st-none">{t.notInConfig}</span>;
  return (
    <ul className="st-runs">
      {runs.map((r, i) => (
        <li key={i}>
          <span className="mono">{runLabel(r)}</span> {fill(content.common.games, { n: r.n })}
        </li>
      ))}
    </ul>
  );
}

/** Scene 8: the conditions of the study as a rack of cards, and how the runs are paired game by game.
 *  Nothing here has been played: every card says what it waits for. */
export function Block8Study() {
  const { data, error } = useData<Design>("design");
  return (
    <Scene id="study">
      <div className="col">
        <SceneHead id="study" />
        <p className="lede">{t.p1}</p>
      </div>
      <figure className="figure wide">{!data ? <FigureState error={error} /> : <Figure design={data} />}</figure>
    </Scene>
  );
}

function Figure({ design }: { design: Design }) {
  const ids = design.cards.map((c) => c.id);
  const [id, setId] = useHashState("card", "l16_say", ids);
  const [gameText, setGame] = useHashState("g", "1", GAMES);
  const card = design.cards.find((c) => c.id === id) ?? design.cards[0];
  const words = t.cards[card.id as CardId];
  const pair = design.pairing.find((p) => p.game_index === Number(gameText)) ?? design.pairing[0];

  return (
    <>
      <div className="panel fig-pad">
        <p className="kicker">{t.rackLabel}</p>
        <ul className="st-rack">
          {design.cards.map((c) => (
            <li key={c.id}>
              <button type="button" aria-pressed={c.id === card.id} data-status={c.status} onClick={() => setId(c.id)} data-target={`card:${c.id}`}>
                <strong>{t.cards[c.id as CardId].title}</strong>
                <span className="mono">{t.status[c.status]}</span>
              </button>
            </li>
          ))}
        </ul>

        <div className="st-detail" aria-live="polite" data-target="detail">
          <h3>{words.title}</h3>
          <p className="st-what">{words.what}</p>
          <dl>
            <div>
              <dt>{t.waits}</dt>
              <dd className="mono">{card.waits_for.map((n) => `#${n}`).join("  ")}</dd>
            </div>
            <div>
              <dt>{t.pilot}</dt>
              <dd>
                <Runs runs={card.pilot_runs} />
              </dd>
            </div>
            <div>
              <dt>{t.main}</dt>
              <dd>
                <Runs runs={card.main_runs} />
              </dd>
            </div>
          </dl>
        </div>
        <p className="note">
          <Stamp kind="setup" />{" "}
          {fill(t.sizes, { runs: design.pilot_32b.runs.length, games: design.pilot_32b.games, main: design.main.games.toLocaleString("en") })}
        </p>
      </div>

      <div className="col st-pair-text">
        <p>{t.p2}</p>
      </div>

      <div className="panel fig-pad st-pair" data-target="pairing">
        <p className="kicker">{fill(t.pairTitle, { i: pair.game_index })}</p>
        <input
          className="scrub"
          type="range"
          min={1}
          max={design.pairing.length}
          step={1}
          value={pair.game_index}
          aria-label={t.pairControl}
          onChange={(e) => setGame(e.target.value)}
        />
        <div className="st-pair-grid" aria-live="polite">
          <p>
            <span className="kicker">{t.seed}</span>
            <strong className="mono st-seed">{pair.seed}</strong>
          </p>
          {Object.entries(pair.order).map(([round, roles]) => (
            <p key={round}>
              <span className="kicker">
                {t.order}, {fill(t.round, { n: round })}
              </span>
              <span className="st-order">
                {roles.map((role, i) => (
                  <span key={role}>
                    {i > 0 && <span aria-hidden="true"> → </span>}
                    <RoleName role={role} />
                  </span>
                ))}
              </span>
            </p>
          ))}
        </div>
        <ul className="st-lanes" aria-hidden="true">
          {design.pilot_32b.runs.map((r, i) => (
            <li key={i}>
              <span className="mono">{runLabel(r)}</span>
              <span className="st-lane">
                {design.pairing.map((p) => (
                  <i key={p.game_index} data-on={p.game_index === pair.game_index} />
                ))}
              </span>
            </li>
          ))}
        </ul>
        <p className="note">{t.caption}</p>
        <Source files={design.sources} />
      </div>
    </>
  );
}
