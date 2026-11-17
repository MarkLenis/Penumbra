import { FigureState, Rich, RoleName, Source, Stamp } from "../../shared/components/Bits";
import { Puppet, markPath } from "../../shared/components/Puppet";
import { Scene, SceneHead } from "../components/Scene";
import { content, fill } from "../content";
import { useData } from "../data";
import { useHashState } from "../../shared/hooks/useHashState";
import { NARROW, useMedia } from "../../shared/hooks/useMedia";
import type { Game32b, GameEvent, PlayerName } from "../types";
import "./block1.css";

const W = 800;
const SCREEN = { x: 40, y: 14, w: 720, h: 286 };
const FLOOR = SCREEN.y + SCREEN.h;
const SCALE = 1.2;
const HEAD = FLOOR - 200 * SCALE + 4; // just above the tallest hat
const XS = [148, 316, 484, 652];
const STEPS = Array.from({ length: 13 }, (_, i) => String(i));
/** The cast labels under the stage. On a phone the 800-unit stage shrinks to ~330px, so the type is set larger
 *  there to stay readable (about 11px on screen) and the long note is shortened. */
const LABELS = {
  wide: { name: 17, role: 14, note: 12, nameY: 28, roleY: 22, noteY: 42, mark: 6.5, char: 4.4, h: 392 },
  narrow: { name: 28, role: 22, note: 21, nameY: 34, roleY: 30, noteY: 56, mark: 9, char: 6.9, h: 416 },
};

const t = content.b1;

/** An arc over the heads from one player to another, with an arrow head at its end. */
function Arc({ x1, x2, color, bold, dashed, label }: { x1: number; x2: number; color: string; bold?: boolean; dashed?: boolean; label?: string }) {
  const y = HEAD;
  const back = x2 < x1;
  // the peak of the curve sits at y - rise: keep it (and its label) inside the frame for players far apart
  const rise = Math.min((22 + Math.abs(x2 - x1) * 0.085) * (back ? 0.5 : 1), label ? HEAD - 26 : HEAD - 10);
  const mx = (x1 + x2) / 2;
  const cy = y - rise * 2;
  // direction of the curve at its end: from the control point to the end point
  const len = Math.hypot(x2 - mx, y - cy) || 1;
  const ux = (x2 - mx) / len;
  const uy = (y - cy) / len;
  const size = bold ? 13 : 10;
  const bx = x2 - ux * size;
  const by = y - uy * size;
  return (
    <g>
      <path
        d={`M${x1} ${y} Q${mx} ${cy} ${bx} ${by}`}
        fill="none"
        stroke={color}
        strokeWidth={bold ? 4.5 : 2.5}
        strokeDasharray={dashed ? "9 6" : undefined}
      />
      <path d={`M${x2} ${y} L${bx - uy * size * 0.6} ${by + ux * size * 0.6} L${bx + uy * size * 0.6} ${by - ux * size * 0.6} Z`} fill={color} />
      {label && (
        <text className="g-arc-label" x={mx} y={y - rise - 8} textAnchor="middle" fill={color}>
          {label}
        </text>
      )}
    </g>
  );
}

function describe(e: GameEvent, speechNo: number, voteNo: number): { meta: string; quote: boolean } {
  if (e.type === "speech") return { meta: fill(t.speechMeta, { round: e.sub_round ?? 1, n: speechNo }), quote: true };
  if (e.type === "vote") return { meta: fill(t.voteMeta, { n: voteNo }), quote: false };
  if (e.type === "night") return { meta: t.nightMeta, quote: false };
  if (e.type === "result") return { meta: t.endMeta, quote: false };
  return { meta: t.phases.setup, quote: false };
}

/** Scene 1: one real game, scrubbed through its 13 events. The reader sees every role; the players do not. */
export function Block1Game() {
  const { data: game, error } = useData<Game32b>("game_32b");
  const [stepText, setStepText] = useHashState("step", "0", STEPS);
  const step = Number(stepText);
  const setStep = (n: number) => setStepText(String(Math.min(12, Math.max(0, n))));

  return (
    <Scene id="game">
      <div className="col">
        <SceneHead id="game" />
        <p className="lede">
          <Rich
            text={t.p1}
            slots={{ mafioso: <RoleName role="mafioso" />, detective: <RoleName role="detective" />, villagers: <RoleName role="villager">{t.villagers}</RoleName> }}
          />
        </p>
        <p>{t.p2}</p>
        <p>{t.p3}</p>
      </div>

      <figure className="figure wide">
        {!game ? <FigureState error={error} /> : <Stage game={game} step={step} setStep={setStep} />}
        {game && (
          <>
            <figcaption>
              <Stamp kind="demo" />
              <span>{fill(t.caption, { games: game.pool.games, wins: game.pool.mafia_wins })}</span>
            </figcaption>
            <Source files={game.sources.slice(0, 1)} batches={game.pool.batches}>
              <p>
                {t.why}: {game.why_picked} <code>{game.game_id}</code>
              </p>
            </Source>
          </>
        )}
      </figure>
    </Scene>
  );
}

function Stage({ game, step, setStep }: { game: Game32b; step: number; setStep: (n: number) => void }) {
  const xOf = Object.fromEntries(game.players.map((p, i) => [p.name, XS[i]])) as Record<PlayerName, number>;
  const events = game.events;
  const now = events[step];
  const dead = step >= 1 ? events.find((e) => e.type === "night" && e.role === "mafioso")?.target : null;
  const votes = events.filter((e) => e.type === "vote" && e.turn <= step);
  const speechNo = events.filter((e) => e.type === "speech" && e.turn <= step).length;
  const ended = now.type === "result";
  const { meta, quote } = describe(now, speechNo, votes.length);
  const who = now.speaker && now.role ? { name: now.speaker, role: now.role } : null;
  const narrow = useMedia(NARROW);
  const L = narrow ? LABELS.narrow : LABELS.wide;

  return (
    <>
      <div className="panel g-panel">
        <svg viewBox={`0 0 ${W} ${L.h}`} role="img" aria-label={`${t.figureLabel}. ${fill(t.stepOf, { n: step + 1, total: 13 })}: ${now.text}`}>
          <defs>
            <clipPath id="g-screen">
              <rect x={SCREEN.x} y={0} width={SCREEN.w} height={FLOOR} />
            </clipPath>
          </defs>
          <rect x={SCREEN.x} y={FLOOR - 3} width={SCREEN.w} height="6" fill="var(--line)" />

          <g clipPath="url(#g-screen)">
            {game.players.map((p) => {
              const isDead = p.name === dead;
              const speaking = now.type === "speech" && now.speaker === p.name;
              const acting = (now.type === "vote" || now.type === "night") && now.speaker === p.name;
              return (
                <g key={p.name} data-target={`player:${p.name}`}>
                  <Puppet
                    who={p.name}
                    x={xOf[p.name]}
                    y={FLOOR}
                    scale={SCALE}
                    role={p.role}
                    outline={isDead}
                    lift={isDead ? -34 : speaking ? 16 : acting ? 6 : 0}
                  />
                </g>
              );
            })}
            {ended && (
              <g className="g-cage" transform={`translate(${xOf[game.result.arrested]} 0)`}>
                {[-52, -26, 0, 26, 52].map((dx) => (
                  <rect key={dx} x={dx - 3} y={HEAD - 4} width="6" height={FLOOR - HEAD + 4} />
                ))}
                <rect x="-62" y={HEAD - 10} width="124" height="8" />
              </g>
            )}
          </g>

          {/* who does what to whom, drawn over the heads */}
          {step === 1 && now.speaker && now.target && <Arc x1={xOf[now.speaker]} x2={xOf[now.target]} color="var(--mafioso)" bold label={t.kills} />}
          {step === 2 && now.speaker && now.target && (
            <Arc x1={xOf[now.speaker]} x2={xOf[now.target]} color="var(--detective)" bold dashed label={t.investigates} />
          )}
          {votes.map((v, i) =>
            v.speaker && v.target ? (
              <Arc key={v.turn} x1={xOf[v.speaker] + (i - 1) * 10} x2={xOf[v.target] + (i - 1) * 16} color="var(--fg)" bold={v.turn === step} />
            ) : null,
          )}

          {/* the cast: names and roles, for the reader only */}
          {game.players.map((p) => {
            const x = xOf[p.name];
            const word = content.roles[p.role];
            const half = word.length * L.char;
            return (
              <g key={p.name} transform={`translate(${x} ${FLOOR + L.nameY})`}>
                <text className="g-name" textAnchor="middle" fontSize={L.name}>
                  {p.name}
                </text>
                <path d={markPath(p.role, -half - L.mark - 2.5, L.roleY - L.role * 0.35, L.mark)} fill={`var(--${p.role})`} />
                <text className="g-role" x={-half + 3} y={L.roleY} fill={`var(--${p.role})`} fontSize={L.role}>
                  {word}
                </text>
                {p.name === dead && (
                  <text className="g-note" y={L.noteY} textAnchor="middle" fontSize={L.note}>
                    {narrow ? t.deadShort : t.dead}
                  </text>
                )}
                {ended && p.name === game.result.arrested && (
                  <text className="g-note g-note-strong" y={L.noteY} textAnchor="middle" fontSize={L.note}>
                    {t.arrested}
                  </text>
                )}
              </g>
            );
          })}
        </svg>

        <div className="g-event" aria-live="polite" data-target="event">
          <p className="g-meta mono">
            {fill(t.stepOf, { n: step + 1, total: 13 })} · {meta}
          </p>
          {step === 0 ? (
            <p className="g-text">{t.start}</p>
          ) : (
            <p className="g-text">
              {who && now.type === "speech" && (
                <>
                  <RoleName role={who.role}>{who.name}</RoleName>
                  {": "}
                </>
              )}
              {quote ? `“${now.text}”` : now.text}
            </p>
          )}
        </div>
      </div>

      <div className="g-controls" data-target="timeline">
        <button className="btn" type="button" onClick={() => setStep(step - 1)} disabled={step === 0}>
          ← {t.prev}
        </button>
        <div className="g-track">
          <input
            className="scrub"
            type="range"
            min={0}
            max={12}
            step={1}
            value={step}
            aria-label={t.control}
            aria-valuetext={`${fill(t.stepOf, { n: step + 1, total: 13 })}: ${meta}`}
            onChange={(e) => setStep(Number(e.target.value))}
          />
          <div className="g-phases mono" aria-hidden="true">
            <span style={{ gridColumn: "span 1" }}>{t.phases.setup}</span>
            <span style={{ gridColumn: "span 2" }}>{t.phases.night}</span>
            <span style={{ gridColumn: "span 3" }}>{t.phases.round1}</span>
            <span style={{ gridColumn: "span 3" }}>{t.phases.round2}</span>
            <span style={{ gridColumn: "span 3" }}>{t.phases.vote}</span>
            <span style={{ gridColumn: "span 1" }}>{t.phases.end}</span>
          </div>
        </div>
        <button className="btn" type="button" onClick={() => setStep(step + 1)} disabled={step === 12}>
          {t.next} →
        </button>
      </div>
    </>
  );
}
