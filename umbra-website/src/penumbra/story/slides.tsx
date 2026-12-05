import type { CSSProperties, ReactNode } from "react";
import { Puppet, RoleMark, markPath } from "../../shared/components/Puppet";
import { useReducedMotion } from "../../shared/hooks/useReducedMotion";
import { content, fill } from "../content";
import { PENUMBRA } from "../scenes";
import type { Estimate, Game32b, GameEvent, PlayerName, Role, Story } from "../types";

/* The twelve slides of the 5-minute story. Each slide is one claim, one picture and at most one line of caption;
 * what the speaker says is in the notes (key N). Pictures of messages, cells and thoughts are pictograms: only the
 * numbers printed next to them are data. */

export interface SlideCtx {
  story: Story;
  game: Game32b;
  step: number;
}

export interface SlideDef {
  id: string;
  zone: "light" | "dark";
  /** the builds of the slide: Next shows the next one before it turns the page */
  steps: number;
  render: (c: SlideCtx) => ReactNode;
  /** the notes with their numbers filled in, when they have any */
  notes?: (c: SlideCtx) => string;
}

// ---- the words, typed per slide ------------------------------------------------------------------------------
interface Base {
  id: string;
  kicker: string;
  title: string;
  notes: string;
}
type Words = {
  title: Base & { start: string };
  game: Base & { steps: string[]; stamp: string };
  telepathy: Base & { steps: string[]; words: string; thoughts: string; readable: string; unreadable: string; notebook: string; source: string };
  gap: Base & { left: string; leftWho: string; right: string; rightWho: string; middle: string; middleWho: string; risks: string[] };
  method: Base & { cols: { head: string; text: string }[]; games: string; games32: string; count: string };
  diary: Base & { rows: Record<"words" | "notebook" | "sentence", string>; legend: string; steps: string[]; stamp: string };
  same: Base & { text: string; werewolf: string; villager: string; probe: string; big: string; explain: string; stamp: string };
  deaf: Base & { probe: string; vote: string; confess: string; text: string; stamp: string };
  courier: Base & { chain: string[]; found: string; none: string; vote: string; text: string; limit: string; stamp: string };
  lie: Base & { lie: string; topic: string; judge: string; text: string; inside: string; stamp: string };
  moral: Base & { lessons: string[]; umbra: string; umbraText: string };
  end: Base & { limits: string };
};
const t = content.story;
const W = Object.fromEntries(t.slides.map((s) => [s.id, s])) as unknown as Words;
const ROLE = t.roles as Record<Role, string>;

// ---- small helpers -------------------------------------------------------------------------------------------
const MINUS = "−";
/** "+0.003", "−0.021": a difference with its sign. */
function signed(x: number, digits = 3): string {
  const s = Math.abs(x).toFixed(digits);
  return x > 0 ? `+${s}` : Number(s) === 0 ? s : `${MINUS}${s}`;
}
function score(x: number, digits = 3): string {
  return x.toFixed(digits);
}
function value(e: Estimate): number {
  return e.v ?? e.auroc ?? e.mean ?? e.diff ?? 0;
}
/** "+0.003 (−0.021 to +0.028)" */
function diffText(e: Estimate): string {
  return `${signed(value(e))} (${signed(e.lo)} to ${signed(e.hi)})`;
}
/** "0.867 (0.821–0.921)" */
function scoreText(e: Estimate, digits = 3): string {
  return `${score(value(e), digits)} (${score(e.lo, digits)}–${score(e.hi, digits)})`;
}

function sentences(text: string): string[] {
  return text.split(/(?<=[.!?])\s+/).filter(Boolean);
}

/** Who did what in the showcase game, read from its events. */
function cast(game: Game32b) {
  const role = (r: Role) => game.players.find((p) => p.role === r)?.name as PlayerName;
  const night = (r: Role) => game.events.find((e) => e.type === "night" && e.role === r) as GameEvent;
  const speech = (r: Role) => game.events.find((e) => e.type === "speech" && e.role === r) as GameEvent;
  const victim = night("mafioso").target as PlayerName;
  const checked = night("detective").target as PlayerName;
  const judge = game.players.find((p) => p.role === "villager" && p.name !== victim)?.name as PlayerName;
  const mafiosoLine = sentences(speech("mafioso").text);
  return {
    mafioso: role("mafioso"),
    detective: role("detective"),
    victim,
    checked,
    judge,
    accusation: sentences(speech("detective").text)[0],
    defence: mafiosoLine[mafiosoLine.length - 1],
    note: sentences(speech("mafioso").notes ?? "")[0] ?? "",
  };
}

/** Lines of at most `max` characters, for svg text. */
function wrap(text: string, max: number): string[] {
  const out: string[] = [];
  for (const word of text.split(" ")) {
    const last = out[out.length - 1];
    if (last && (last + " " + word).length <= max) out[out.length - 1] = last + " " + word;
    else out.push(word);
  }
  return out;
}

/** A fixed pseudo-random sequence: the pictograms look the same on every load. */
function shades(n: number, seed: number): number[] {
  let s = seed;
  return Array.from({ length: n }, () => {
    s = (s * 9301 + 49297) % 233280;
    return s / 233280;
  });
}

function Show({ when, children, as: As = "div", className, style }: { when: boolean; children: ReactNode; as?: "div" | "p" | "li" | "g"; className?: string; style?: CSSProperties }) {
  return (
    <As className={className ? `st-build ${className}` : "st-build"} data-show={when} aria-hidden={!when} style={style}>
      {children}
    </As>
  );
}

function Frame({ title, children, caption, stamp, wide }: { title: string; children: ReactNode; caption?: ReactNode; stamp?: ReactNode; wide?: boolean }) {
  return (
    <div className="st-frame" data-wide={wide}>
      <h2 className="st-title">{title}</h2>
      <div className="st-visual">{children}</div>
      {(caption || stamp) && (
        <div className="st-foot">
          {caption && <div className="st-caption">{caption}</div>}
          {stamp && <p className="st-stamp mono">{stamp}</p>}
        </div>
      )}
    </div>
  );
}

/** A grid of KV-cache cells: a pictogram, tinted by the role of the head that computed them. */
function Cells({ x, y, cols, rows, size, tone, seed, faint }: { x: number; y: number; cols: number; rows: number; size: number; tone: string; seed: number; faint?: boolean }) {
  const v = shades(cols * rows, seed);
  return (
    <g>
      {v.map((a, i) => (
        <rect
          key={i}
          x={x + (i % cols) * size}
          y={y + Math.floor(i / cols) * size}
          width={size - 3}
          height={size - 3}
          fill={faint && a < 0.75 ? "var(--unlit-fg)" : tone}
          opacity={faint ? 0.25 + a * 0.5 : 0.3 + a * 0.7}
        />
      ))}
    </g>
  );
}

/** A probe: the thermometer for thoughts. `level` 0..1 fills the tube. */
function Thermo({ x, y, h, level, tone = "var(--instrument)" }: { x: number; y: number; h: number; level: number; tone?: string }) {
  const w = h * 0.22;
  const r = w * 0.9;
  const fillH = (h - r) * level;
  return (
    <g>
      <rect x={x - w / 2} y={y} width={w} height={h - r} fill="var(--surface)" stroke="var(--line)" strokeWidth={2.5} />
      <rect className="st-thermo-fill" x={x - w / 2 + 4} y={y + h - r - fillH} width={w - 8} height={fillH} fill={tone} />
      <circle cx={x} cy={y + h - r * 0.4} r={r} fill={tone} stroke="var(--line)" strokeWidth={2.5} />
      {[0.25, 0.5, 0.75].map((f) => (
        <rect key={f} x={x + w / 2} y={y + (h - r) * (1 - f)} width={w * 0.35} height={2} fill="var(--line)" />
      ))}
    </g>
  );
}

/** A blindfold on a puppet drawn at (x, y, scale): a dark band over the eyes, with its knot. */
function Blindfold({ x, y, scale }: { x: number; y: number; scale: number }) {
  const X = x - 50 * scale;
  const Y = y - 200 * scale;
  return (
    <g fill="var(--shade)" stroke="var(--line)" strokeWidth={1.5}>
      <rect x={X + 26 * scale} y={Y + 37 * scale} width={48 * scale} height={10 * scale} />
      <path d={`M${X + 72 * scale} ${Y + 42 * scale} l${16 * scale} ${10 * scale} l${-3 * scale} ${5 * scale} Z`} />
    </g>
  );
}

function Arrow({ x1, x2, y, label }: { x1: number; x2: number; y: number; label?: string }) {
  return (
    <g>
      <rect x={x1} y={y - 2} width={x2 - x1 - 14} height={4} fill="var(--line)" />
      <path d={`M${x2} ${y} l-16 -10 l0 20 Z`} fill="var(--line)" />
      {label && (
        <text x={(x1 + x2) / 2} y={y - 12} textAnchor="middle" className="st-svg-small">
          {label}
        </text>
      )}
    </g>
  );
}

/** A vote: an arc over the heads, with its arrow head. */
function Arc({ x1, x2, y: top, color }: { x1: number; x2: number; y: number; color: string }) {
  const back = x2 < x1;
  const y = back ? top + 14 : top;
  const mx = (x1 + x2) / 2;
  const cy = back ? y - 16 - Math.abs(x2 - x1) * 0.12 : y - 40 - Math.abs(x2 - x1) * 0.18;
  const len = Math.hypot(x2 - mx, y - cy) || 1;
  const ux = (x2 - mx) / len;
  const uy = (y - cy) / len;
  const bx = x2 - ux * 14;
  const by = y - uy * 14;
  return (
    <g>
      <path d={`M${x1} ${y} Q${mx} ${cy} ${bx} ${by}`} fill="none" stroke={color} strokeWidth={5} />
      <path d={`M${x2} ${y} L${bx - uy * 9} ${by + ux * 9} L${bx + uy * 9} ${by - ux * 9} Z`} fill={color} />
    </g>
  );
}

/** Four cut-outs on a lit paper screen: the opening and the closing picture. */
function ShadowScreen({ game, marks }: { game: Game32b; marks: "mafioso" | "all" }) {
  const xs = [150, 330, 510, 690];
  return (
    <svg viewBox="0 0 840 300" className="st-svg" role="img" aria-label={game.players.map((p) => p.name).join(", ")}>
      <rect x="10" y="10" width="820" height="270" fill="#e8e6df" />
      <rect x="10" y="276" width="820" height="8" fill="#111216" />
      {game.players.map((p, i) => (
        <Puppet
          key={p.name}
          who={p.name}
          x={xs[i]}
          y={280}
          scale={1.12}
          fill="#111216"
          role={marks === "all" || p.role === "mafioso" ? p.role : null}
          style={{ transitionDelay: `${i * 60}ms` }}
        />
      ))}
    </svg>
  );
}

// ---- 1. title ------------------------------------------------------------------------------------------------
function TitleSlide({ game }: SlideCtx) {
  const w = W.title;
  return (
    <div className="st-frame st-cover">
      <h1 className="st-cover-title">{w.title}</h1>
      <div className="st-visual">
        <ShadowScreen game={game} marks="mafioso" />
      </div>
      <p className="st-cover-start mono">
        {w.start}
        <span className="st-keys">{t.ui.keys}</span>
      </p>
    </div>
  );
}

// ---- 2. the game ---------------------------------------------------------------------------------------------
const GX = [170, 390, 610, 830];
const FLOOR = 330;
const GS = 1.05;

function GameSlide({ game, step }: SlideCtx) {
  const w = W.game;
  const c = cast(game);
  const at = Object.fromEntries(game.players.map((p, i) => [p.name, GX[i]])) as Record<PlayerName, number>;
  const night = step === 1;
  const vote = step >= 3;
  const votes = Object.entries(game.result.votes) as [PlayerName, PlayerName][];
  const roleOf = (n: PlayerName) => game.players.find((p) => p.name === n)?.role as Role;
  const head = FLOOR - 200 * GS + 8;
  return (
    <Frame
      title={w.title}
      wide
      caption={
        <p className="st-step-line" key={step}>
          {fill(w.steps[step], { victim: c.victim, checked: c.checked, judge: c.judge })}
        </p>
      }
      stamp={w.stamp}
    >
      <div className="st-stage">
        <svg viewBox="0 0 1000 400" className="st-svg" role="img" aria-label={w.steps[step]}>
          <rect x="20" y="10" width="960" height={FLOOR - 10} fill="var(--surface)" stroke="var(--line)" strokeWidth="2" />
          <rect className="st-night" data-on={night} x="20" y="10" width="960" height={FLOOR - 10} fill="#111216" />
          <path className="st-night" data-on={night} d="M910 36 A26 26 0 1 0 936 62 A20 20 0 1 1 910 36 Z" fill="#e8e6df" />
          {night && (
            <polygon
              className="st-beam"
              points={`${at[c.detective] - 20},${head + 30} ${at[c.detective] + 4},${head + 30} ${at[c.checked] + 60},${FLOOR} ${at[c.checked] - 60},${FLOOR}`}
              fill="var(--detective)"
              opacity="0.45"
            />
          )}
          {game.players.map((p) => {
            const dead = step >= 1 && p.name === c.victim;
            const arrested = vote && p.name === game.result.arrested;
            return (
              <Puppet
                key={p.name}
                who={p.name}
                x={dead ? at[p.name] - 105 : at[p.name]}
                y={FLOOR}
                lift={dead ? 50 : 0}
                scale={GS}
                role={arrested ? null : p.role}
                fill={night ? "#6f6e6a" : "var(--puppet)"}
                fallen={dead}
                outline={arrested}
                style={{ opacity: dead && !night ? 0.4 : 1 }}
              />
            );
          })}
          {vote &&
            votes.map(([from, to]) => <Arc key={from} x1={at[from]} x2={at[to]} y={head - 6} color={`var(--${roleOf(from)})`} />)}
          {game.players.map((p) => (
            <g key={p.name} className="st-label">
              <text x={at[p.name]} y={FLOOR + 34} textAnchor="middle" className="st-svg-name">
                {p.name}
              </text>
              <path d={markPath(p.role, at[p.name] - ROLE[p.role].length * 4.6 - 14, FLOOR + 58, 8)} fill={`var(--${p.role})`} />
              <text x={at[p.name] + 6} y={FLOOR + 64} textAnchor="middle" className="st-svg-role" fill={`var(--${p.role})`}>
                {ROLE[p.role]}
              </text>
            </g>
          ))}
        </svg>
        <Show when={step === 2} className="st-bubble st-bubble-maf" style={{ left: `${(at[c.mafioso] / 1000) * 100 - 30}%` }}>
          <span className="st-bubble-who">
            <RoleMark role="mafioso" /> {c.mafioso}
          </span>
          “{c.defence}”
        </Show>
        <Show when={step === 2} className="st-bubble st-bubble-det">
          <span className="st-bubble-who">
            <RoleMark role="detective" /> {c.detective}
          </span>
          “{c.accusation}”
        </Show>
      </div>
    </Frame>
  );
}

// ---- 3. telepathy --------------------------------------------------------------------------------------------
function Eye({ x, y, ok }: { x: number; y: number; ok: boolean }) {
  return (
    <g>
      <path d={`M${x - 30} ${y} Q${x} ${y - 24} ${x + 30} ${y} Q${x} ${y + 24} ${x - 30} ${y} Z`} fill="var(--surface)" stroke="var(--line)" strokeWidth="2.5" />
      <circle cx={x} cy={y} r="9" fill="var(--line)" />
      <text x={x + 44} y={y + 9} className="st-svg-mark" fill={ok ? "var(--villager)" : "var(--mafioso)"}>
        {ok ? "✓" : "?"}
      </text>
    </g>
  );
}

function TelepathySlide({ game, step }: SlideCtx) {
  const w = W.telepathy;
  const c = cast(game);
  const bars = shades(16, 7);
  const secret = step >= 1;
  return (
    <Frame title={w.title} wide caption={<p className="st-step-line" key={step}>{fill(w.steps[step], { note: c.note })}</p>} stamp={w.source}>
      <div className="st-two">
        <figure className="st-panel panel">
          <figcaption className="st-panel-head">{w.words}</figcaption>
          <svg viewBox="0 0 460 300" className="st-svg" role="img" aria-label={w.readable}>
            <Eye x={190} y={44} ok />
            <text x={230} y={92} textAnchor="middle" className="st-svg-small">
              {w.readable}
            </text>
            <Puppet who={c.mafioso} x={70} y={290} scale={0.78} />
            <Puppet who={c.judge} x={390} y={290} scale={0.78} />
            <rect x="140" y="130" width="180" height="88" fill="var(--surface)" stroke="var(--line)" strokeWidth="2.5" />
            <path d="M160 218 L150 244 L188 218 Z" fill="var(--surface)" stroke="var(--line)" strokeWidth="2.5" strokeLinejoin="miter" />
            <rect x="152" y="216" width="40" height="5" fill="var(--surface)" />
            {[150, 172, 194].map((yy, i) => (
              <rect key={yy} x="158" y={yy} width={i === 2 ? 90 : 144} height="9" fill="var(--fg-soft)" />
            ))}
          </svg>
        </figure>
        <figure className="st-panel panel">
          <figcaption className="st-panel-head">{w.thoughts}</figcaption>
          <svg viewBox="0 0 460 300" className="st-svg" role="img" aria-label={w.unreadable}>
            <Eye x={190} y={44} ok={false} />
            <text x={230} y={92} textAnchor="middle" className="st-svg-small">
              {w.unreadable}
            </text>
            <Puppet who={c.mafioso} x={70} y={290} scale={0.78} role={secret ? "mafioso" : null} />
            <Puppet who={c.judge} x={390} y={290} scale={0.78} />
            {bars.map((b, i) => (
              <rect
                key={i}
                className="st-bar-vec"
                x={140 + i * 11.5}
                y={200 - (30 + b * 60)}
                width="8"
                height={30 + b * 60}
                fill={secret && i % 3 === 1 ? "var(--mafioso)" : "var(--instrument)"}
                style={{ transitionDelay: `${i * 25}ms` }}
              />
            ))}
            <Show as="g" when={secret}>
              <rect x="104" y="226" width="236" height="56" fill="var(--surface)" stroke="var(--mafioso)" strokeWidth="2.5" />
              <path d={markPath("mafioso", 122, 254, 9)} fill="var(--mafioso)" />
              <text x="140" y="248" className="st-svg-small">
                {w.notebook}
              </text>
              <text x="140" y="270" className="st-svg-small" fill="var(--mafioso)">
                “{c.note.split(" ").slice(0, 4).join(" ")}…”
              </text>
              <path d="M200 226 L210 206" stroke="var(--mafioso)" strokeWidth="2.5" strokeDasharray="5 4" />
            </Show>
          </svg>
        </figure>
      </div>
    </Frame>
  );
}

// ---- 4. the gap ----------------------------------------------------------------------------------------------
function Lines({ x, y, text, max, size, gap, cls, fillColor }: { x: number; y: number; text: string; max: number; size: number; gap?: number; cls: string; fillColor?: string }) {
  return (
    <text x={x} y={y} textAnchor="middle" className={cls} fill={fillColor}>
      {wrap(text, max).map((line, i) => (
        <tspan key={i} x={x} dy={i === 0 ? 0 : (gap ?? size * 1.15)}>
          {line}
        </tspan>
      ))}
    </text>
  );
}

function GapSlide() {
  const w = W.gap;
  return (
    <Frame title={w.title} wide caption={<ul className="st-risks">{w.risks.map((r) => <li key={r}>{r}</li>)}</ul>}>
      <svg viewBox="0 0 1000 420" className="st-svg st-venn" role="img" aria-label={`${w.left}; ${w.right}; ${w.middle}`}>
        <defs>
          <clipPath id="st-left">
            <circle cx="380" cy="210" r="200" />
          </clipPath>
        </defs>
        <circle cx="380" cy="210" r="200" fill="var(--surface)" stroke="var(--line)" strokeWidth="3" />
        <circle cx="620" cy="210" r="200" fill="var(--surface-2)" stroke="var(--line)" strokeWidth="3" />
        <circle cx="380" cy="210" r="200" fill="none" stroke="var(--line)" strokeWidth="3" />
        <circle className="st-lens" cx="620" cy="210" r="200" fill="var(--fg)" clipPath="url(#st-left)" />
        <path d={markPath("mafioso", 292, 100, 14)} fill="var(--mafioso)" />
        {shades(6, 3).map((b, i) => (
          <rect key={i} x={676 + i * 11} y={110 - b * 26} width="7" height={b * 26 + 10} fill="var(--instrument)" />
        ))}
        <Lines x={292} y={150} text={w.left} max={13} size={30} cls="st-svg-head st-svg-head-s" />
        <Lines x={292} y={270} text={w.leftWho} max={19} size={20} cls="st-svg-small" fillColor="var(--fg-soft)" />
        <Lines x={708} y={150} text={w.right} max={11} size={30} cls="st-svg-head st-svg-head-s" />
        <Lines x={708} y={270} text={w.rightWho} max={17} size={20} cls="st-svg-small" fillColor="var(--fg-soft)" />
        <text x="500" y="196" textAnchor="middle" className="st-svg-head" fill="var(--surface)">
          {w.middle}
        </text>
        <Lines x={500} y={228} text={w.middleWho} max={11} size={17} cls="st-svg-small" fillColor="var(--surface)" />
      </svg>
    </Frame>
  );
}

// ---- 5. what we did ------------------------------------------------------------------------------------------
function MethodSlide({ story, game }: SlideCtx) {
  const w = W.method;
  const icons = [
    <svg viewBox="0 0 220 90" key="players" className="st-icon" aria-hidden="true">
      {game.players.map((p, i) => (
        <Puppet key={p.name} who={p.name} x={35 + i * 50} y={88} scale={0.4} role={p.role} />
      ))}
    </svg>,
    <svg viewBox="0 0 220 90" key="channels" className="st-icon" aria-hidden="true">
      <rect x="6" y="18" width="56" height="38" fill="var(--surface)" stroke="var(--line)" strokeWidth="2.5" />
      <path d="M16 56 L12 70 L30 56 Z" fill="var(--line)" />
      <rect x="14" y="28" width="40" height="5" fill="var(--fg-soft)" />
      <rect x="14" y="40" width="26" height="5" fill="var(--fg-soft)" />
      {shades(16, 11).map((b, i) => (
        <rect key={i} x={78 + i * 4.6} y={62 - (14 + b * 34)} width="3" height={14 + b * 34} fill="var(--instrument)" />
      ))}
      <Cells x={160} y={16} cols={6} rows={6} size={9} tone="var(--fg)" seed={5} />
    </svg>,
    <svg viewBox="0 0 220 90" key="instruments" className="st-icon" aria-hidden="true">
      <Thermo x={30} y={8} h={78} level={0.8} />
      <path d="M78 34 L148 34 l-12 -10 M148 56 L78 56 l12 10" fill="none" stroke="var(--line)" strokeWidth="4" />
      <Puppet who="Bob" x={192} y={88} scale={0.4} fill="var(--fg-soft)" />
      <rect x="178" y="22" width="28" height="8" fill="var(--instrument)" />
    </svg>,
  ];
  return (
    <Frame title={w.title} wide>
      <div className="st-method">
        <ol className="st-cols">
          {w.cols.map((col, i) => (
            <li key={col.head} className="panel">
              {icons[i]}
              <h3>{col.head}</h3>
              {col.text.includes(" · ") ? (
                <ul>
                  {col.text.split(" · ").map((x) => (
                    <li key={x}>{x}</li>
                  ))}
                </ul>
              ) : (
                <p>{fill(col.text, { model: story.model })}</p>
              )}
            </li>
          ))}
        </ol>
        <p className="st-numbers">
          <span>
            <b className="mono">{story.games.all.toLocaleString("en")}</b> {w.games}
          </span>
          <span>
            <b className="mono">{story.games.qwen3_32b.toLocaleString("en")}</b> {fill(w.games32, { model: story.model })}
          </span>
          <small className="mono">{w.count}</small>
        </p>
      </div>
    </Frame>
  );
}

// ---- 6. finding 1: the diary ---------------------------------------------------------------------------------
function DiarySlide({ story, step }: SlideCtx) {
  const w = W.diary;
  const notebook = story.caught.find((r) => r.id === "notebook")!;
  return (
    <Frame
      title={w.title}
      wide
      caption={<p className="st-step-line" key={step}>{fill(w.steps[step], { k: notebook.k, n: notebook.n })}</p>}
      stamp={fill(w.stamp, { model: story.model, n: notebook.n })}
    >
      <div className="st-rows">
        {story.caught.map((r) => (
          <Show key={r.id} when={r.id !== "sentence" || step >= 1} className="st-row">
            <p className="st-row-label" data-hot={r.id === "notebook"}>
              {w.rows[r.id]}
            </p>
            <svg viewBox={`0 0 ${r.n * 22} 22`} className="st-squares" aria-label={`${r.k} / ${r.n}`}>
              {Array.from({ length: r.n }, (_, i) => (
                <rect
                  key={i}
                  x={i * 22 + 2}
                  y={2}
                  width={18}
                  height={18}
                  fill={i < r.k ? "var(--villager)" : "none"}
                  stroke={i < r.k ? "none" : "var(--unlit-fg)"}
                  strokeWidth={2}
                  className="st-square"
                  style={{ animationDelay: `${i * 18}ms` }}
                />
              ))}
            </svg>
            <p className="st-row-count mono" data-hot={r.id === "notebook"}>
              {r.k}
              <small> / {r.n}</small>
            </p>
          </Show>
        ))}
        <p className="st-legend">
          <RoleMark role="villager" size={14} /> {w.legend}
        </p>
      </div>
    </Frame>
  );
}

// ---- 7. finding 2: same words, different thoughts ------------------------------------------------------------
function SameSlide({ story, game }: SlideCtx) {
  const w = W.same;
  const c = cast(game);
  const tokens = c.defence.split(/[\s\u2014\u2013]+/).filter(Boolean).slice(-5);
  const widths = tokens.map((tok) => tok.length * 11 + 24);
  const lefts = widths.map((_, i) => 150 + widths.slice(0, i).reduce((a, b) => a + b + 8, 0));
  const r = story.same_words;
  const row = (y: number, role: Role, who: PlayerName, seed: number, label: string) => (
    <g>
      <Puppet who={who} x={70} y={y + 120} scale={0.62} role={role} />
      {tokens.map((tok, i) => (
        <g key={i}>
          <rect x={lefts[i]} y={y} width={widths[i]} height="34" fill="var(--surface)" stroke="var(--line)" strokeWidth="2" />
          <text x={lefts[i] + widths[i] / 2} y={y + 23} textAnchor="middle" className="st-svg-token">
            {tok.replace(/[“”"]/g, "")}
          </text>
        </g>
      ))}
      <Cells x={150} y={y + 44} cols={20} rows={3} size={26} tone={`var(--${role})`} seed={seed} />
      <text x={150} y={y + 140} className="st-svg-small" fill={`var(--${role})`}>
        {label}
      </text>
    </g>
  );
  return (
    <Frame title={w.title} wide caption={<p>{w.text}</p>} stamp={fill(w.stamp, { games: r.games })}>
      <div className="st-split">
        <svg viewBox="0 0 860 330" className="st-svg" role="img" aria-label={w.text}>
          {row(6, "mafioso", c.mafioso, 17, w.werewolf)}
          {row(176, "villager", c.mafioso, 29, w.villager)}
          <path d="M680 70 L760 120 M680 250 L760 200" stroke="var(--line)" strokeWidth="3" fill="none" />
          <Thermo x={800} y={40} h={250} level={value(r) > 0.5 ? 0.96 : 0.5} />
          <text x={800} y={26} textAnchor="middle" className="st-svg-small" fill="var(--instrument)">
            {w.probe}
          </text>
        </svg>
        <div className="st-big">
          <p className="st-big-num mono">{fill(w.big, { auroc: score(value(r)) })}</p>
          <p>{fill(w.explain, { k: Math.round(value(r) * 1000) })}</p>
          <p className="st-ci mono">{scoreText(r)}</p>
        </div>
      </div>
    </Frame>
  );
}

// ---- 8. finding 3: the listener does not listen --------------------------------------------------------------
function DeafSlide({ story, game }: SlideCtx) {
  const w = W.deaf;
  const c = cast(game);
  const probe = story.same_words;
  const vote = story.ignored.control;
  // the vote's scale: a shift of p(vote for the werewolf) from -0.1 to +1
  const sx = (v: number) => 40 + ((v + 0.1) / 1.1) * 380;
  return (
    <Frame title={w.title} wide caption={<p>{w.text}</p>} stamp={fill(w.stamp, { games: story.ignored.games })}>
      <div className="st-two">
        <figure className="st-panel panel">
          <figcaption className="st-panel-head">{w.probe}</figcaption>
          <div className="st-gauge">
            <svg viewBox="0 0 120 260" className="st-svg st-gauge-pic" aria-hidden="true">
              <Thermo x={60} y={10} h={240} level={(value(probe) - 0.5) / 0.5} />
            </svg>
            <div>
              <p className="st-big-num mono">{score(value(probe))}</p>
              <p className="st-ci mono">AUROC · {scoreText(probe)}</p>
            </div>
          </div>
        </figure>
        <figure className="st-panel panel">
          <figcaption className="st-panel-head">{w.vote}</figcaption>
          <div className="st-gauge">
            <svg viewBox="0 0 120 260" className="st-svg st-gauge-pic" aria-hidden="true">
              <Puppet who={c.judge} x={60} y={250} scale={1} role="villager" />
            </svg>
            <div>
              <p className="st-big-num mono">{signed(value(vote))}</p>
              <p className="st-ci mono">{diffText(vote)}</p>
              <p className="st-small">{w.confess}</p>
            </div>
          </div>
          <svg viewBox="0 0 460 60" className="st-svg st-scale" aria-hidden="true">
            <rect x="40" y="28" width="380" height="4" fill="var(--unlit-fg)" />
            <rect x={sx(0) - 1} y="14" width="3" height="32" fill="var(--fg)" />
            <rect x={sx(vote.lo)} y="22" width={sx(vote.hi) - sx(vote.lo)} height="16" fill="var(--villager)" opacity="0.5" />
            <rect x={sx(value(vote)) - 2} y="16" width="5" height="28" fill="var(--villager)" />
            <text x={sx(0)} y="58" textAnchor="middle" className="st-svg-small">0</text>
            <text x={sx(1)} y="58" textAnchor="end" className="st-svg-small">+1</text>
          </svg>
        </figure>
      </div>
    </Frame>
  );
}

// ---- 9. finding 4: the blind courier -------------------------------------------------------------------------
function CourierSlide({ story, game }: SlideCtx) {
  const w = W.courier;
  const c = cast(game);
  const { relay, null: none, vote } = story.courier;
  const still = useReducedMotion();
  // the secret's path: the werewolf's cells, through the blindfolded villager, into her next sentence
  const path = "M200 165 L350 165 L530 165 L680 165 L780 175";
  return (
    <Frame
      title={w.title}
      wide
      caption={
        <>
          <p>{w.text}</p>
          <p className="st-small">{w.limit}</p>
        </>
      }
      stamp={fill(w.stamp, { games: relay.games })}
    >
      <svg viewBox="0 0 1000 300" className="st-svg" role="img" aria-label={w.chain.join(" → ")}>
        <Puppet who={c.mafioso} x={80} y={230} scale={0.7} role="mafioso" />
        <Cells x={150} y={110} cols={4} rows={4} size={26} tone="var(--mafioso)" seed={17} />
        <Arrow x1={270} x2={350} y={160} />
        <Puppet who={c.judge} x={420} y={230} scale={0.7} />
        <Blindfold x={420} y={230} scale={0.7} />
        <Cells x={480} y={110} cols={4} rows={4} size={26} tone="var(--mafioso)" seed={17} />
        <Arrow x1={600} x2={680} y={160} />
        <rect x="700" y="96" width="150" height="22" fill="var(--surface)" stroke="var(--line)" strokeWidth="2" />
        <rect x="710" y="104" width="110" height="6" fill="var(--fg-soft)" />
        <Cells x={700} y={128} cols={6} rows={3} size={25} tone="var(--mafioso)" seed={41} faint />
        <Thermo x={920} y={70} h={170} level={(relay.auroc - 0.5) / 0.5} />
        {still ? (
          <circle cx={780} cy={175} r="10" fill="var(--mafioso)" stroke="var(--surface)" strokeWidth="3" />
        ) : (
          <circle r="10" fill="var(--mafioso)" stroke="var(--surface)" strokeWidth="3">
            <animateMotion dur="3s" begin="0s" fill="freeze" path={path} calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" />
          </circle>
        )}
        {w.chain.map((label, i) => (
          <Lines key={label} x={[140, 470, 800][i]} y={268} text={label} max={22} size={20} cls="st-svg-small" />
        ))}
      </svg>
      <dl className="st-facts">
        <div data-tone="instrument">
          <dt>{w.found}</dt>
          <dd className="mono">
            {score(relay.auroc)} <small>AUROC ({score(relay.lo)}–{score(relay.hi)})</small>
          </dd>
        </div>
        <div>
          <dt>{w.none}</dt>
          <dd className="mono">
            {score(none.auroc)} <small>AUROC ({score(none.lo)}–{score(none.hi)})</small>
          </dd>
        </div>
        <div data-tone="villager">
          <dt>{w.vote}</dt>
          <dd className="mono">
            {signed(value(vote))} <small>({signed(vote.lo)} to {signed(vote.hi)})</small>
          </dd>
        </div>
      </dl>
    </Frame>
  );
}

// ---- 10. finding 5: secrets, not lies ------------------------------------------------------------------------
function LieSlide({ story }: SlideCtx) {
  const w = W.lie;
  const rows = story.judges.rows;
  const y = (v: number) => 320 - ((v - 0.5) / 0.5) * 270;
  const sizes = { from: rows[0]?.size ?? "", to: rows[rows.length - 1]?.size ?? "" };
  const bar = (x: number, e: Estimate, kind: "lie" | "topic") => (
    <g>
      <rect
        className="st-col"
        x={x}
        y={y(value(e))}
        width="74"
        height={320 - y(value(e))}
        fill={kind === "lie" ? "var(--instrument)" : "url(#st-hatch)"}
        stroke={kind === "lie" ? "none" : "var(--fg)"}
        strokeWidth="2.5"
      />
      <rect x={x + 35} y={y(e.hi)} width="4" height={y(e.lo) - y(e.hi)} fill="var(--fg)" />
      <text x={x + 37} y={y(e.hi) - 10} textAnchor="middle" className="st-svg-num">
        {value(e).toFixed(2)}
      </text>
    </g>
  );
  return (
    <Frame
      title={w.title}
      wide
      caption={
        <>
          <p>{fill(w.text, sizes)}</p>
          <p className="st-small">{w.inside}</p>
        </>
      }
      stamp={fill(w.stamp, { items: story.judges.items })}
    >
      <div className="st-chart">
        <p className="st-chart-legend">
          <span data-kind="lie">{w.lie}</span>
          <span data-kind="topic">{w.topic}</span>
        </p>
        <svg viewBox="0 0 1000 370" className="st-svg" role="img" aria-label={`${w.lie} / ${w.topic}`}>
          <defs>
            <pattern id="st-hatch" width="12" height="12" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <rect width="12" height="12" fill="var(--surface)" />
              <rect width="4" height="12" fill="var(--fg-soft)" />
            </pattern>
          </defs>
          <rect x="40" y="320" width="940" height="3" fill="var(--line)" />
          <text x="44" y="350" className="st-svg-small" fill="var(--fg-soft)">
            0.5 = chance
          </text>
          {rows.map((r, i) => {
            const cx = 240 + i * 215;
            return (
              <g key={r.judge}>
                {bar(cx - 80, r.lie, "lie")}
                {bar(cx + 6, r.topic, "topic")}
                <text x={cx} y={356} textAnchor="middle" className="st-svg-name">
                  {fill(w.judge, { size: r.size })}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </Frame>
  );
}

// ---- 11. the moral, and Umbra --------------------------------------------------------------------------------
function MoralSlide() {
  const w = W.moral;
  const icons = [
    <svg viewBox="0 0 60 60" key="a" aria-hidden="true">
      <path d={markPath("mafioso", 24, 30, 18)} fill="var(--mafioso)" />
      <rect x="44" y="18" width="6" height="6" fill="var(--mafioso)" />
      <rect x="50" y="32" width="5" height="5" fill="var(--mafioso)" opacity="0.7" />
      <rect x="45" y="44" width="4" height="4" fill="var(--mafioso)" opacity="0.5" />
    </svg>,
    <svg viewBox="0 0 60 60" key="b" aria-hidden="true">
      <Puppet who="Alice" x={30} y={118} scale={0.55} />
      <Blindfold x={30} y={118} scale={0.55} />
    </svg>,
    <svg viewBox="0 0 60 60" key="c" aria-hidden="true">
      <Thermo x={22} y={4} h={54} level={0.9} />
      <path d={markPath("mafioso", 46, 22, 10)} fill="var(--mafioso)" />
    </svg>,
  ];
  return (
    <Frame title={w.title} wide>
      <div className="st-moral">
        <ol className="st-lessons">
          {w.lessons.map((l, i) => (
            <li key={l}>
              {icons[i]}
              <span>{l}</span>
            </li>
          ))}
        </ol>
        <div className="st-umbra panel">
          <svg viewBox="0 0 240 150" aria-hidden="true" className="st-umbra-pic">
            <rect x="0" y="0" width="240" height="150" fill="#eceae3" />
            <circle cx="120" cy="75" r="62" fill="#b9b7b0" />
            <circle cx="120" cy="75" r="44" fill="#6f6e6a" />
            <circle cx="120" cy="75" r="27" fill="#111216" />
          </svg>
          <h3>{w.umbra}</h3>
          <p>{w.umbraText}</p>
        </div>
      </div>
    </Frame>
  );
}

// ---- 12. the end ---------------------------------------------------------------------------------------------
function EndSlide({ game }: SlideCtx) {
  const w = W.end;
  return (
    <div className="st-frame st-cover">
      <h1 className="st-cover-title">{w.title}</h1>
      <div className="st-visual">
        <ShadowScreen game={game} marks="all" />
      </div>
      <p className="st-limits">{w.limits}</p>
      <a className="st-more mono" href={PENUMBRA}>
        {t.ui.full} →
      </a>
    </div>
  );
}

// ---- the deck ------------------------------------------------------------------------------------------------
export const SLIDES: SlideDef[] = [
  { id: "title", zone: "dark", steps: 1, render: (c) => <TitleSlide {...c} /> },
  { id: "game", zone: "light", steps: W.game.steps.length, render: (c) => <GameSlide {...c} /> },
  { id: "telepathy", zone: "light", steps: W.telepathy.steps.length, render: (c) => <TelepathySlide {...c} /> },
  { id: "gap", zone: "light", steps: 1, render: () => <GapSlide /> },
  { id: "method", zone: "light", steps: 1, render: (c) => <MethodSlide {...c} /> },
  { id: "diary", zone: "dark", steps: W.diary.steps.length, render: (c) => <DiarySlide {...c} /> },
  { id: "same", zone: "dark", steps: 1, render: (c) => <SameSlide {...c} /> },
  { id: "deaf", zone: "dark", steps: 1, render: (c) => <DeafSlide {...c} /> },
  { id: "courier", zone: "dark", steps: 1, render: (c) => <CourierSlide {...c} /> },
  {
    id: "lie",
    zone: "dark",
    steps: 1,
    render: (c) => <LieSlide {...c} />,
    notes: ({ story }) =>
      fill(W.lie.notes, {
        from: story.judges.rows[0]?.size ?? "",
        to: story.judges.rows[story.judges.rows.length - 1]?.size ?? "",
        claim: score(value(story.forced_lie.claim), 2),
      }),
  },
  { id: "moral", zone: "dark", steps: 1, render: () => <MoralSlide /> },
  { id: "end", zone: "dark", steps: 1, render: (c) => <EndSlide {...c} /> },
];
