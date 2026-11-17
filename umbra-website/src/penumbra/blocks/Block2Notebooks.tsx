import { useRef, useState } from "react";
import { FigureState, RoleName, Segmented, Source, Stamp } from "../../shared/components/Bits";
import { Scene, SceneHead } from "../components/Scene";
import { content, fill } from "../content";
import { useData } from "../data";
import { useDrag } from "../../shared/hooks/useDrag";
import { useHashCommand } from "../../shared/hooks/useHashCommand";
import { useHashState } from "../../shared/hooks/useHashState";
import type { Game32b, GameEvent } from "../types";
import "../components/charts.css";
import "./block2.css";

const t = content.b2;
const TURNS = ["1", "2", "vote"] as const;
type Turn = (typeof TURNS)[number];
const START = 6; // the curtain starts a little open, so that there is something behind it to see

/** Scene 2: one turn of the mafioso. In front of the curtain the line it says; behind it the first line of its
 *  prompt and its private notes. The reader draws the curtain. */
export function Block2Notebooks() {
  const { data: game, error } = useData<Game32b>("game_32b");
  return (
    <Scene id="notebooks">
      <div className="col">
        <SceneHead id="notebooks" />
        <p className="lede">{t.p1}</p>
        <p>{t.p2}</p>
      </div>
      <figure className="figure wide">
        {!game ? (
          <FigureState error={error} />
        ) : (
          <>
            <Curtain game={game} />
            <figcaption>
              <Stamp kind="demo" />
              <span>{t.caption}</span>
            </figcaption>
            <Source files={game.sources} batches={game.batches}>
              <p>
                {content.common.handPicked}: <code>{game.game_id}</code>. {game.why_picked}
              </p>
              {game.pool.mafioso_hid && <p>{game.pool.mafioso_hid.source}</p>}
            </Source>
          </>
        )}
      </figure>
      <div className="col after-figure">
        <p>{t.p3}</p>
      </div>
    </Scene>
  );
}

function Curtain({ game }: { game: Game32b }) {
  const [turn, setTurn] = useHashState("turn", "1", TURNS) as [Turn, (v: Turn) => void];
  const [pos, setPos] = useState(START);
  useHashCommand("curtain", (v) => setPos(Math.min(100, Math.max(0, Number(v) || 0))));
  const card = useRef<HTMLDivElement | null>(null);
  const drag = useDrag({ track: () => card.current, onDrag: ({ fx }) => setPos(Math.round(fx * 100)) });

  const mine = game.events.filter((e) => e.role === "mafioso" && (e.type === "speech" || e.type === "vote"));
  const event = (turn === "vote" ? mine.find((e) => e.type === "vote") : mine.filter((e) => e.type === "speech")[Number(turn) - 1]) as GameEvent;
  const name = event.speaker ?? "";
  const roleLine = fill(game.role_line.split("\n")[0], { name });
  const hid = game.pool.mafioso_hid;
  const drawn = pos > 60;

  return (
    <div className="panel fig-pad">
      <Segmented
        legend={t.pick}
        name="turn"
        value={turn}
        options={TURNS.map((v) => ({ value: v, label: v === "vote" ? t.vote : fill(t.round, { n: v }) }))}
        onChange={setTurn}
      />

      <div className="nb-card" ref={card} data-target="card">
        <div className="nb-back">
          <p className="kicker">{t.roleLine}</p>
          <p className="nb-role" data-target="role-line">
            <RoleName role="mafioso">{roleLine}</RoleName>
          </p>
          <p className="kicker">{fill(t.back, { name })}</p>
          <p className="nb-notes" data-target="notes">
            {event.notes}
          </p>
        </div>
        <div className="nb-front" style={{ transform: `translateX(${pos}%)` }} aria-hidden={drawn} data-target="line">
          <p className="kicker">{fill(t.front, { name })}</p>
          <p className="nb-line">{event.type === "speech" ? `“${event.text}”` : event.text}</p>
        </div>
        <div className="nb-edge" style={{ left: `${pos}%` }} title={t.hint} {...drag}>
          <span aria-hidden="true">↔</span>
        </div>
      </div>

      <div className="nb-controls">
        <input
          className="scrub"
          type="range"
          min={0}
          max={100}
          value={pos}
          aria-label={t.control}
          onChange={(e) => setPos(Number(e.target.value))}
        />
        <button className="btn" type="button" onClick={() => setPos(drawn ? START : 100)}>
          {drawn ? t.close : t.open}
        </button>
      </div>

      {hid && (
        <p className="nb-count" data-target="count">
          {fill(t.count, { k: hid.k, n: hid.n })} {hid.read_by_hand && <Stamp kind="byHand" />}
        </p>
      )}
    </div>
  );
}
