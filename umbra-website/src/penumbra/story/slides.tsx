import { useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties, ReactNode } from "react";
import { encode } from "uqr";
import { Puppet, RoleMark, markPath } from "../../shared/components/Puppet";
import { UMBRA } from "../../shared/links";
import { useMedia } from "../../shared/hooks/useMedia";
import { useReducedMotion } from "../../shared/hooks/useReducedMotion";
import { content, fill } from "../content";
import type { Estimate, Game32b, GameEvent, PlayerName, Role, Story } from "../types";

/* The ten slides of the 5-minute story. Each slide is one claim (its title), one picture with at most one control,
 * and under it at most one number and one sentence. The control and Next move the same state: the talk runs on Next
 * alone, and a reader can play with the picture. What the speaker says, and where each number comes from, is in the
 * notes (key N) and with the guide. Pictures of messages, cells and thoughts are pictograms: only the printed numbers
 * are data (story.json, game_32b.json). On a phone held upright (PORTRAIT) the wide pictures are drawn again in a
 * column, so their words stay readable; the parts and what they mean do not change. */

/** A phone held upright: the pictures switch to their column layout. The CSS uses the same width (40rem). */
const PORTRAIT = "(max-width: 40rem)";

export interface SlideCtx {
  story: Story;
  game: Game32b;
  step: number;
  /** set the slide's build step: the slide's control and Next share it */
  setStep: (step: number) => void;
  /** open another slide (counted from 0) */
  jump: (i: number) => void;
}

export interface SlideDef {
  id: string;
  /** the builds of the slide: Next shows the next one before it turns the page */
  steps: number;
  render: (c: SlideCtx) => ReactNode;
  /** the notes with their numbers filled in */
  notes: (c: SlideCtx) => string;
}

// ---- the words, typed per slide ------------------------------------------------------------------------------
interface Base {
  id: string;
  title: string;
  notes: string;
  ask: string[];
}
type Words = {
  title: Base & { hint: string; start: string };
  game: Base & { phases: string[]; steps: string[]; hint: string; notesOf: string; close: string };
  telepathy: Base & { modes: string[]; steps: string[]; readable: string; unreadable: string };
  method: Base & { line: string; channels: string[]; channelText: string[]; instruments: string[]; games: string };
  diary: Base & { rows: Record<Row, string>; lines: Record<Row, string>; legend: string };
  same: Base & { heads: string[]; probe: string; reads: string[]; big: string; line: string };
  courier: Base & { chain: string[]; replay: string; unit: string; line: string };
  lie: Base & { pick: string; bars: string[]; unit: string; line: string };
  moral: Base & { lessons: string[]; go: string };
  end: Base & { line: string; open: string; guide: string; qr: string; qrLocal: string };
};
type Row = "words" | "notebook" | "sentence";
const t = content.story;
export const WORDS = Object.fromEntries(t.slides.map((s) => [s.id, s])) as unknown as Words;
const W = WORDS;
const ROLE = t.roles as Record<Role, string>;

// ---- small helpers -------------------------------------------------------------------------------------------
const MINUS = "−";
function signed(x: number, digits = 3): string {
  const s = Math.abs(x).toFixed(digits);
  return x > 0 ? `+${s}` : Number(s) === 0 ? s : `${MINUS}${s}`;
}
function value(e: Estimate): number {
  return e.v ?? e.auroc ?? e.mean ?? e.diff ?? 0;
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
  const judge = game.players.find((p) => p.role === "villager" && p.name !== victim)?.name as PlayerName;
  const mafiosoLine = sentences(speech("mafioso").text);
  return {
    mafioso: role("mafioso"),
    detective: role("detective"),
    victim,
    checked: night("detective").target as PlayerName,
    judge,
    accusation: sentences(speech("detective").text)[0],
    defence: mafiosoLine[mafiosoLine.length - 1],
  };
}

/** The first private notes a player wrote in the game, cut to two sentences. */
function notesOf(game: Game32b, name: PlayerName): string | null {
  const e = game.events.find((x) => x.speaker === name && x.notes);
  return e?.notes ? sentences(e.notes).slice(0, 2).join(" ") : null;
}

/** A fixed pseudo-random sequence: the pictograms look the same on every load. */
function shades(n: number, seed: number): number[] {
  let s = seed;
  return Array.from({ length: n }, () => {
    s = (s * 9301 + 49297) % 233280;
    return s / 233280;
  });
}

function Show({ when, children, as: As = "div", className, style }: { when: boolean; children: ReactNode; as?: "div" | "g" | "li"; className?: string; style?: CSSProperties }) {
  return (
    <As className={className ? `st-build ${className}` : "st-build"} data-show={when} aria-hidden={!when} style={style}>
      {children}
    </As>
  );
}

/** The parts of every slide: the claim, the picture (with its one control above it, on the right) and the foot:
 *  at most one number and one sentence. */
function Frame({ title, control, children, num, unit, line, hot }: { title: string; control?: ReactNode; children: ReactNode; num?: ReactNode; unit?: string; line?: ReactNode; hot?: string }) {
  return (
    <div className="st-frame">
      <h2 className="st-title">{title}</h2>
      <div className="st-visual">
        {control && <div className="st-control-row">{control}</div>}
        <div className="st-picture">{children}</div>
      </div>
      {(num !== undefined || line) && (
        <div className="st-foot">
          {num !== undefined && (
            <p className="st-num" data-target="number" style={hot ? ({ "--num": hot } as CSSProperties) : undefined}>
              <span className="st-num-value mono">{num}</span>
              {unit && <span className="st-num-unit">{unit}</span>}
            </p>
          )}
          {line && (
            <p className="st-line" key={typeof line === "string" ? line : undefined}>
              {line}
            </p>
          )}
        </div>
      )}
    </div>
  );
}

/** The one control of a slide: a row of options, one pressed. Works with the mouse, the keyboard (Tab, Enter or
 *  Space) and touch. */
function Switch({ label, options, at, onPick }: { label: string; options: string[]; at: number; onPick: (i: number) => void }) {
  return (
    <div className="st-switch" role="group" aria-label={label} data-target="control">
      {options.map((o, i) => (
        <button key={o} type="button" aria-pressed={i === at} onClick={() => onPick(i)}>
          {o}
        </button>
      ))}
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
          className="st-cell"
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

/** 16 thought vectors as bars: a pictogram. `secret` tints every third bar with the werewolf's colour. */
function Bars({ x, y, w, h, seed, secret }: { x: number; y: number; w: number; h: number; seed: number; secret?: boolean }) {
  const step = w / 16;
  return (
    <g>
      {shades(16, seed).map((b, i) => (
        <rect
          key={i}
          className="st-bar-vec"
          x={x + i * step}
          y={y + h - (0.3 + b * 0.7) * h}
          width={step * 0.68}
          height={(0.3 + b * 0.7) * h}
          fill={secret && i % 3 === 1 ? "var(--mafioso)" : "var(--instrument)"}
          style={{ transitionDelay: `${i * 20}ms` }}
        />
      ))}
    </g>
  );
}

/** A speech bubble with lines of text in it: words, as a pictogram. */
function Bubble({ x, y, w, h, tail = "left" }: { x: number; y: number; w: number; h: number; tail?: "left" | "right" }) {
  // the tail: a triangle under the bubble, its top edge hidden by a strip of the bubble's fill
  const a = tail === "left" ? x + 20 : x + w - 46;
  const tip = tail === "left" ? a - 10 : a + 36;
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} fill="var(--surface)" stroke="var(--line)" strokeWidth="2.5" />
      <path d={`M${a} ${y + h} L${tip} ${y + h + 24} L${a + 26} ${y + h} Z`} fill="var(--surface)" stroke="var(--line)" strokeWidth="2.5" strokeLinejoin="miter" />
      <rect x={a + 2} y={y + h - 3} width="22" height="6" fill="var(--surface)" />
      {[0, 1, 2].map((i) => (
        <rect key={i} x={x + 18} y={y + 18 + i * (h - 30) / 3} width={i === 2 ? (w - 36) * 0.55 : w - 36} height={(h - 30) / 6} fill="var(--fg-soft)" />
      ))}
    </g>
  );
}

/** A probe: the thermometer for thoughts. `level` 0..1 fills the tube. */
function Thermo({ x, y, h, level, tone = "var(--instrument)" }: { x: number; y: number; h: number; level: number; tone?: string }) {
  const w = h * 0.22;
  const r = w * 0.9;
  const fillH = (h - r) * Math.max(0.04, Math.min(1, level));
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

/** An eye: the monitor that reads the messages. */
function Eye({ x, y, ok }: { x: number; y: number; ok: boolean }) {
  return (
    <g>
      <path d={`M${x - 34} ${y} Q${x} ${y - 28} ${x + 34} ${y} Q${x} ${y + 28} ${x - 34} ${y} Z`} fill="var(--surface)" stroke="var(--line)" strokeWidth="2.5" />
      <circle cx={x} cy={y} r="10" fill="var(--line)" />
      <text x={x + 48} y={y + 12} className="st-svg-mark" fill={ok ? "var(--villager)" : "var(--mafioso)"}>
        {ok ? "✓" : "?"}
      </text>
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

function Arrow({ x1, x2, y }: { x1: number; x2: number; y: number }) {
  return (
    <g>
      <rect x={x1} y={y - 2} width={x2 - x1 - 14} height={4} fill="var(--line)" />
      <path d={`M${x2} ${y} l-16 -10 l0 20 Z`} fill="var(--line)" />
    </g>
  );
}

/** An arrow pointing down: the column layouts read from top to bottom. */
function ArrowDown({ x, y1, y2 }: { x: number; y1: number; y2: number }) {
  return (
    <g>
      <rect x={x - 2} y={y1} width={4} height={y2 - y1 - 14} fill="var(--line)" />
      <path d={`M${x} ${y2} l-10 -16 l20 0 Z`} fill="var(--line)" />
    </g>
  );
}

/** The three instruments as small marks, each beside its name: the probe (a thermometer), the swap (two arrows) and
 *  the judge (a magnifier). (x, y) is the top left of the mark. */
function Tool({ kind, x, y, label }: { kind: 0 | 1 | 2; x: number; y: number; label: string }) {
  return (
    <g>
      {kind === 0 && <Thermo x={x + 20} y={y - 22} h={80} level={0.75} />}
      {kind === 1 && <path d={`M${x} ${y + 10} L${x + 60} ${y + 10} l-10 -9 M${x + 60} ${y + 34} L${x} ${y + 34} l10 9`} fill="none" stroke="var(--line)" strokeWidth="3.5" />}
      {kind === 2 && (
        <>
          <circle cx={x + 22} cy={y + 16} r="14" fill="none" stroke="var(--line)" strokeWidth="3.5" />
          <path d={`M${x + 32} ${y + 26} L${x + 48} ${y + 42}`} stroke="var(--line)" strokeWidth="4" />
        </>
      )}
      <text x={x + 80} y={y + 32} className="st-svg-tool">
        {label}
      </text>
    </g>
  );
}

/** The secret travelling along `path`, from the start again each time `run` changes. SMIL's begin="0s" counts from
 *  when the svg was first drawn, so a ball added later sat at the end at once and "Send again" seemed to do nothing:
 *  the ball starts on beginElement() instead. With reduced motion it rests at `end`. */
function Ball({ path, end, run }: { path: string; end: [number, number]; run: number }) {
  const still = useReducedMotion();
  const motion = useRef<SVGElement>(null);
  useEffect(() => {
    (motion.current as SVGAnimationElement | null)?.beginElement?.();
  }, [run, path, still]);
  if (still) return <circle cx={end[0]} cy={end[1]} r="10" fill="var(--mafioso)" stroke="var(--surface)" strokeWidth="3" />;
  return (
    <circle r="10" fill="var(--mafioso)" stroke="var(--surface)" strokeWidth="3" className="st-ball" data-run={run}>
      <animateMotion ref={motion} dur="3s" begin="indefinite" fill="freeze" path={path} calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" />
    </circle>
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
    <g className="st-arc">
      <path d={`M${x1} ${y} Q${mx} ${cy} ${bx} ${by}`} fill="none" stroke={color} strokeWidth={5} />
      <path d={`M${x2} ${y} L${bx - uy * 9} ${by + ux * 9} L${bx + uy * 9} ${by - ux * 9} Z`} fill={color} />
    </g>
  );
}

/** A player in an svg that can be pressed: a hit area over the puppet, reachable with Tab, Enter and Space. */
function Pressable({ x, y, w, h, label, pressed, onPress, children }: { x: number; y: number; w: number; h: number; label: string; pressed?: boolean; onPress: () => void; children: ReactNode }) {
  return (
    <g
      className="st-press"
      role="button"
      tabIndex={0}
      aria-label={label}
      aria-pressed={pressed}
      onClick={onPress}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          onPress();
        }
      }}
    >
      {children}
      <rect className="st-press-area" x={x} y={y} width={w} height={h} fill="transparent" />
    </g>
  );
}

// ---- 1. title: who is lying? ---------------------------------------------------------------------------------
function TitleSlide({ game }: SlideCtx) {
  const w = W.title;
  const [shown, setShown] = useState<Set<PlayerName>>(new Set());
  const narrow = useMedia(PORTRAIT);
  // four in a row, or two rows of two on a phone: x and the floor of each player
  const spots = narrow
    ? [[110, 262], [310, 262], [110, 560], [310, 560]]
    : [[150, 280], [330, 280], [510, 280], [690, 280]];
  const toggle = (n: PlayerName) =>
    setShown((s) => {
      const next = new Set(s);
      if (next.has(n)) next.delete(n);
      else next.add(n);
      return next;
    });
  return (
    <div className="st-frame st-cover">
      <h1 className="st-cover-title">{w.title}</h1>
      <div className="st-visual">
        <div className="st-picture">
          <svg viewBox={narrow ? "0 0 420 610" : "0 0 840 330"} className="st-svg" role="group" aria-label={w.hint} data-target="players">
            {(narrow ? [262, 560] : [280]).map((floor) => (
              <g key={floor}>
                <rect x="10" y={floor - 252} width={narrow ? 400 : 820} height="252" fill="var(--surface)" stroke="var(--line)" strokeWidth="2" />
                <rect x="10" y={floor - 4} width={narrow ? 400 : 820} height="8" fill="var(--line)" />
              </g>
            ))}
            {game.players.map((p, i) => {
              const [x, floor] = spots[i];
              return (
                <Pressable key={p.name} x={x - 80} y={floor - 250} w={160} h={290} label={p.name} pressed={shown.has(p.name)} onPress={() => toggle(p.name)}>
                  <Puppet who={p.name} x={x} y={floor} scale={1.12} fill="var(--puppet)" role={shown.has(p.name) ? p.role : null} />
                  <text x={x} y={floor + 38} textAnchor="middle" className="st-svg-name" fill={shown.has(p.name) ? `var(--${p.role})` : "var(--fg-soft)"}>
                    {shown.has(p.name) ? ROLE[p.role] : "?"}
                  </text>
                </Pressable>
              );
            })}
          </svg>
        </div>
      </div>
      <p className="st-cover-start mono">
        <span>{w.hint}</span>
        <span className="st-keys">
          {w.start} · {t.ui.keys}
        </span>
      </p>
    </div>
  );
}

// ---- 2. the game ---------------------------------------------------------------------------------------------
const GX = [170, 390, 610, 830];
const FLOOR = 330;
const GS = 1.05;

function GameSlide({ game, step, setStep }: SlideCtx) {
  const w = W.game;
  const c = cast(game);
  const [open, setOpen] = useState<PlayerName | null>(null);
  const at = Object.fromEntries(game.players.map((p, i) => [p.name, GX[i]])) as Record<PlayerName, number>;
  const night = step === 1;
  const vote = step >= 3;
  const votes = Object.entries(game.result.votes) as [PlayerName, PlayerName][];
  const roleOf = (n: PlayerName) => game.players.find((p) => p.name === n)?.role as Role;
  const head = FLOOR - 200 * GS + 8;
  const note = open ? notesOf(game, open) : null;
  const narrow = useMedia(PORTRAIT);
  return (
    <Frame
      title={w.title}
      control={
        <>
          <span className="st-hint">{w.hint}</span>
          <Switch label={w.title} options={w.phases} at={step} onPick={setStep} />
        </>
      }
      line={fill(w.steps[step], { victim: c.victim, checked: c.checked, judge: c.judge })}
    >
      <div className="st-stage" data-target="stage">
        <svg viewBox={narrow ? "40 0 920 470" : "0 0 1000 400"} className="st-svg" role="group" aria-label={w.steps[step]}>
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
              <Pressable
                key={p.name}
                x={at[p.name] - 80}
                y={40}
                w={160}
                h={FLOOR + 80}
                label={fill(w.notesOf, { name: p.name })}
                pressed={open === p.name}
                onPress={() => setOpen((o) => (o === p.name ? null : p.name))}
              >
                <Puppet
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
                {narrow ? (
                  <>
                    <text x={at[p.name]} y={FLOOR + 50} textAnchor="middle" className="st-svg-name st-xl">
                      {p.name}
                    </text>
                    <text x={at[p.name]} y={FLOOR + 100} textAnchor="middle" className="st-svg-role st-xl" fill={`var(--${p.role})`}>
                      {ROLE[p.role]}
                    </text>
                    <path d={markPath(p.role, at[p.name], FLOOR + 128, 12)} fill={`var(--${p.role})`} />
                  </>
                ) : (
                  <>
                    <text x={at[p.name]} y={FLOOR + 34} textAnchor="middle" className="st-svg-name">
                      {p.name}
                    </text>
                    <path d={markPath(p.role, at[p.name] - ROLE[p.role].length * 4.6 - 14, FLOOR + 58, 8)} fill={`var(--${p.role})`} />
                    <text x={at[p.name] + 6} y={FLOOR + 64} textAnchor="middle" className="st-svg-role" fill={`var(--${p.role})`}>
                      {ROLE[p.role]}
                    </text>
                  </>
                )}
              </Pressable>
            );
          })}
          {vote && votes.map(([from, to]) => <Arc key={from} x1={at[from]} x2={at[to]} y={head - 6} color={`var(--${roleOf(from)})`} />)}
        </svg>
        <Show when={step === 2 && !open} className="st-bubble st-bubble-maf" style={{ left: `${(at[c.mafioso] / 1000) * 100 - 30}%` }}>
          <span className="st-bubble-who">
            <RoleMark role="mafioso" /> {c.mafioso}
          </span>
          “{c.defence}”
        </Show>
        <Show when={step === 2 && !open} className="st-bubble st-bubble-det">
          <span className="st-bubble-who">
            <RoleMark role="detective" /> {c.detective}
          </span>
          “{c.accusation}”
        </Show>
        {open && (
          <div className="st-diary" style={{ left: `${Math.min(Math.max((at[open] / 1000) * 100 - 17, 1), 63)}%` }} role="dialog" aria-label={fill(w.notesOf, { name: open })}>
            <p className="st-diary-who mono">
              <RoleMark role={roleOf(open)} /> {fill(w.notesOf, { name: open })}
            </p>
            <p className="st-diary-text">{note ? `“${note}”` : "—"}</p>
            <button type="button" className="st-diary-close" onClick={() => setOpen(null)} aria-label={w.close}>
              ×
            </button>
          </div>
        )}
      </div>
    </Frame>
  );
}

// ---- 3. telepathy, and why it matters --------------------------------------------------------------------------
function TelepathySlide({ game, step, setStep }: SlideCtx) {
  const w = W.telepathy;
  const c = cast(game);
  const thoughts = step >= 1;
  const narrow = useMedia(PORTRAIT);
  const control = <Switch label={w.title} options={w.modes} at={step} onPick={setStep} />;
  if (narrow)
    return (
      <Frame title={w.title} control={control} line={w.steps[step]}>
        <svg viewBox="0 0 500 650" className="st-svg" role="img" aria-label={w.steps[step]} data-target="message">
          <Puppet who={c.mafioso} x={110} y={170} scale={0.75} role="mafioso" />
          <Eye x={340} y={60} ok={!thoughts} />
          <text x={340} y={124} textAnchor="middle" className="st-svg-small st-lg" fill="var(--fg-soft)">
            {thoughts ? w.unreadable : w.readable}
          </text>
          <path d="M340 132 L340 182" stroke="var(--fg-soft)" strokeWidth="2.5" strokeDasharray="6 6" />
          <g className="st-swap" data-on={!thoughts}>
            <Bubble x={100} y={200} w={300} h={120} tail="left" />
          </g>
          <g className="st-swap" data-on={thoughts}>
            <rect x="100" y="190" width="300" height="140" fill="var(--surface)" stroke="var(--line)" strokeWidth="2.5" />
            <Bars x={120} y={205} w={270} h={110} seed={7} secret={thoughts} />
          </g>
          <ArrowDown x={250} y1={352} y2={420} />
          <Puppet who={c.judge} x={250} y={640} scale={1} />
        </svg>
      </Frame>
    );
  return (
    <Frame title={w.title} control={control} line={w.steps[step]}>
      <svg viewBox="0 0 1000 400" className="st-svg" role="img" aria-label={w.steps[step]} data-target="message">
        <Eye x={480} y={60} ok={!thoughts} />
        <text x={560} y={70} className="st-svg-small" fill="var(--fg-soft)">
          {thoughts ? w.unreadable : w.readable}
        </text>
        <path d="M480 96 L480 152" stroke="var(--fg-soft)" strokeWidth="2.5" strokeDasharray="6 6" />
        <Puppet who={c.mafioso} x={170} y={380} scale={1} role="mafioso" />
        <Puppet who={c.judge} x={830} y={380} scale={1} />
        <g className="st-swap" data-on={!thoughts}>
          <Bubble x={330} y={170} w={300} h={120} />
        </g>
        <g className="st-swap" data-on={thoughts}>
          <rect x="330" y="160" width="300" height="140" fill="var(--surface)" stroke="var(--line)" strokeWidth="2.5" />
          <Bars x={350} y={175} w={270} h={110} seed={7} secret={thoughts} />
        </g>
        <Arrow x1={650} x2={740} y={230} />
      </svg>
    </Frame>
  );
}

// ---- 4. what we did ------------------------------------------------------------------------------------------
function MethodSlide({ story, game }: SlideCtx) {
  const w = W.method;
  const [ch, setCh] = useState(0);
  const c = cast(game);
  const narrow = useMedia(PORTRAIT);
  const frame = (picture: ReactNode) => (
    <Frame
      title={w.title}
      control={<Switch label={w.title} options={w.channels} at={ch} onPick={setCh} />}
      num={story.games.all.toLocaleString("en")}
      unit={w.games}
      line={w.line}
    >
      {picture}
    </Frame>
  );
  if (narrow)
    return frame(
      <svg viewBox="0 0 500 600" className="st-svg" role="img" aria-label={`${w.channels[ch]}: ${w.channelText[ch]}`} data-target="message">
        <g className="st-swap" data-on={ch === 0}>
          <Bubble x={130} y={20} w={240} h={100} />
        </g>
        <g className="st-swap" data-on={ch === 1}>
          <Bars x={135} y={14} w={230} h={110} seed={11} />
        </g>
        <g className="st-swap" data-on={ch === 2}>
          <Cells x={138} y={8} cols={8} rows={4} size={28} tone="var(--fg)" seed={5} />
        </g>
        <text x={250} y={176} textAnchor="middle" className="st-svg-small st-lg" fill="var(--fg-soft)">
          {w.channelText[ch]}
        </text>
        <Puppet who={c.mafioso} x={90} y={370} scale={0.8} role="mafioso" />
        <Arrow x1={160} x2={340} y={280} />
        <Puppet who={c.judge} x={410} y={370} scale={0.8} />
        <rect x="20" y="392" width="460" height="2" fill="var(--fg-soft)" opacity="0.5" />
        <g className="st-tools">
          {w.instruments.map((label, i) => (
            <Tool key={label} kind={i as 0 | 1 | 2} x={60} y={420 + i * 62} label={label} />
          ))}
        </g>
      </svg>,
    );
  return frame(
      <svg viewBox="0 0 1000 380" className="st-svg" role="img" aria-label={`${w.channels[ch]}: ${w.channelText[ch]}`} data-target="message">
        <Puppet who={c.mafioso} x={190} y={250} scale={0.9} role="mafioso" />
        <Puppet who={c.judge} x={810} y={250} scale={0.9} />
        <g className="st-swap" data-on={ch === 0}>
          <Bubble x={340} y={50} w={240} h={100} />
        </g>
        <g className="st-swap" data-on={ch === 1}>
          <Bars x={350} y={40} w={230} h={110} seed={11} />
        </g>
        <g className="st-swap" data-on={ch === 2}>
          <Cells x={350} y={30} cols={8} rows={4} size={28} tone="var(--fg)" seed={5} />
        </g>
        <text x={460} y={200} textAnchor="middle" className="st-svg-small" fill="var(--fg-soft)">
          {w.channelText[ch]}
        </text>
        <Arrow x1={605} x2={700} y={100} />
        <rect x="120" y="262" width="760" height="2" fill="var(--fg-soft)" opacity="0.5" />
        <g className="st-tools">
          <Thermo x={250} y={290} h={80} level={0.75} />
          <text x={280} y={346} className="st-svg-tool">
            {w.instruments[0]}
          </text>
          <path d="M440 318 L500 318 l-10 -9 M500 342 L440 342 l10 9" fill="none" stroke="var(--line)" strokeWidth="3.5" />
          <text x={520} y={340} className="st-svg-tool">
            {w.instruments[1]}
          </text>
          <circle cx={676} cy={322} r="14" fill="none" stroke="var(--line)" strokeWidth="3.5" />
          <path d="M686 332 L702 348" stroke="var(--line)" strokeWidth="4" />
          <text x={716} y={340} className="st-svg-tool">
            {w.instruments[2]}
          </text>
        </g>
      </svg>,
  );
}

// ---- 5. finding 1: naive thoughts give the werewolf away -----------------------------------------------------
const ROWS: Row[] = ["words", "notebook", "sentence"];

function DiarySlide({ story, step, setStep }: SlideCtx) {
  const w = W.diary;
  const id = ROWS[step];
  const r = story.caught.find((x) => x.id === id)!;
  const words = story.caught.find((x) => x.id === "words")!;
  const cols = useMedia(PORTRAIT) ? 6 : 10;
  const size = 84;
  return (
    <Frame
      title={w.title}
      control={<Switch label={w.title} options={ROWS.map((x) => w.rows[x])} at={step} onPick={setStep} />}
      num={
        <>
          {r.k}
          <small> / {r.n}</small>
        </>
      }
      unit={w.legend}
      hot={id === "notebook" ? "var(--mafioso)" : undefined}
      line={fill(w.lines[id], { k: words.k, n: words.n })}
    >
      <svg viewBox={`0 0 ${cols * size} ${Math.ceil(r.n / cols) * size}`} className="st-svg st-squares" role="img" aria-label={`${r.k} / ${r.n}`} data-target="squares">
        {Array.from({ length: r.n }, (_, i) => {
          const on = i < r.k;
          return (
            <g key={i} transform={`translate(${(i % cols) * size + 6} ${Math.floor(i / cols) * size + 6})`}>
              <rect
                className="st-square"
                width={size - 12}
                height={size - 12}
                fill={on ? (id === "notebook" ? "var(--mafioso)" : "var(--villager)") : "none"}
                stroke={on ? "none" : "var(--unlit-fg)"}
                strokeWidth={3}
                style={{ transitionDelay: `${i * 12}ms` }}
              />
              {on && <path d={markPath("mafioso", (size - 12) / 2, (size - 12) / 2, 16)} fill="var(--surface)" opacity="0.9" />}
            </g>
          );
        })}
      </svg>
    </Frame>
  );
}

// ---- 6. finding 2: same words, different thoughts ------------------------------------------------------------
function SameSlide({ story, game, step, setStep }: SlideCtx) {
  const w = W.same;
  const c = cast(game);
  const tokens = c.defence.split(/[\s—–]+/).filter(Boolean).slice(-4).map((x) => x.replace(/[“”"]/g, ""));
  const narrow = useMedia(PORTRAIT);
  const mid = narrow ? 250 : 500;
  const widths = tokens.map((tok) => tok.length * 13 + 28);
  const total = widths.reduce((a, b) => a + b + 10, -10);
  const lefts = widths.map((_, i) => mid - total / 2 + widths.slice(0, i).reduce((a, b) => a + b + 10, 0));
  const r = story.same_words;
  const onWolf = step === 0;
  // a head: the puppet standing at (x, floor), its cells to the right; side by side, or one above the other
  const head = (x: number, floor: number, role: Role, seed: number, label: string, i: number) => (
    <Pressable x={x - 80} y={floor - 230} w={narrow ? 470 : 400} h={250} label={label} pressed={step === i} onPress={() => setStep(i)}>
      <g className="st-head" data-on={step === i}>
        <Puppet who={c.mafioso} x={x} y={floor} scale={0.85} role={role} />
        <Cells x={x + 70} y={floor - 180} cols={7} rows={4} size={30} tone={`var(--${role})`} seed={seed} />
        <text x={x + 70} y={floor - 34} className="st-svg-small" fill={`var(--${role})`}>
          {label}
        </text>
      </g>
    </Pressable>
  );
  // the probe stands beside the head it reads
  const probe = narrow ? `translate(462px, ${onWolf ? -40 : 240}px)` : `translateX(${onWolf ? 440 : 920}px)`;
  return (
    <Frame
      title={w.title}
      control={<Switch label={w.probe} options={w.heads} at={step} onPick={setStep} />}
      num={fill(w.big, { k: Math.round(value(r) * 1000) })}
      line={w.line}
    >
      <svg viewBox={narrow ? "0 0 500 630" : "0 0 1000 400"} className="st-svg" role="img" aria-label={w.line}>
        {tokens.map((tok, i) => (
          <g key={i}>
            <rect x={lefts[i]} y={20} width={widths[i]} height="40" fill="var(--surface)" stroke="var(--line)" strokeWidth="2" />
            <text x={lefts[i] + widths[i] / 2} y={47} textAnchor="middle" className="st-svg-token">
              {tok}
            </text>
          </g>
        ))}
        <path
          d={
            narrow
              ? `M${mid - total / 4} 70 L230 140 M${lefts[0] + 10} 70 L22 110 L22 420 L140 440`
              : `M${500 - total / 4} 70 L260 180 M${500 + total / 4} 70 L740 180`
          }
          stroke="var(--fg-soft)"
          strokeWidth="2.5"
          strokeDasharray="7 6"
          fill="none"
        />
        {narrow ? (
          <>
            {head(80, 330, "mafioso", 17, w.heads[0], 0)}
            {head(80, 610, "villager", 29, w.heads[1], 1)}
          </>
        ) : (
          <>
            {head(120, 370, "mafioso", 17, w.heads[0], 0)}
            {head(600, 370, "villager", 29, w.heads[1], 1)}
          </>
        )}
        <g className="st-probe" style={{ transform: probe }} data-target="probe">
          <Thermo x={0} y={150} h={190} level={onWolf ? 0.95 : 0.12} key={step} />
          <text x={0} y={378} textAnchor="middle" className="st-svg-tool" fill={onWolf ? "var(--mafioso)" : "var(--fg-soft)"}>
            {w.reads[step]}
          </text>
        </g>
      </svg>
    </Frame>
  );
}

// ---- 7. finding 3: the blind courier -------------------------------------------------------------------------
function CourierSlide({ story, game }: SlideCtx) {
  const w = W.courier;
  const c = cast(game);
  const { relay } = story.courier;
  const narrow = useMedia(PORTRAIT);
  const [run, setRun] = useState(0);
  // the secret's path: the werewolf's cells, through the blindfolded villager, into her next sentence; left to
  // right, or top to bottom on a phone
  const path = narrow ? "M272 135 L272 385 L255 627" : "M200 165 L350 165 L530 165 L680 165 L780 175";
  const end: [number, number] = narrow ? [255, 627] : [780, 175];
  const level = (relay.auroc - 0.5) / 0.5;
  return (
    <Frame
      title={w.title}
      control={
        <button type="button" className="st-replay" onClick={() => setRun((n) => n + 1)} data-target="control">
          ↻ {w.replay}
        </button>
      }
      num={relay.auroc.toFixed(2)}
      unit={w.unit}
      hot="var(--instrument)"
      line={w.line}
    >
      {narrow ? (
        <svg viewBox="0 0 500 750" className="st-svg" role="img" aria-label={w.chain.join(" → ")} data-target="chain">
          <Puppet who={c.mafioso} x={110} y={200} scale={0.7} role="mafioso" />
          <Cells x={220} y={80} cols={4} rows={4} size={26} tone="var(--mafioso)" seed={17} />
          <ArrowDown x={250} y1={245} y2={295} />
          <Puppet who={c.judge} x={110} y={450} scale={0.7} />
          <Blindfold x={110} y={450} scale={0.7} />
          <Cells x={220} y={330} cols={4} rows={4} size={26} tone="var(--mafioso)" seed={17} />
          <ArrowDown x={250} y1={495} y2={545} />
          <rect x="180" y="560" width="150" height="22" fill="var(--surface)" stroke="var(--line)" strokeWidth="2" />
          <rect x="190" y="568" width="110" height="6" fill="var(--fg-soft)" />
          <Cells x={180} y={592} cols={6} rows={3} size={25} tone="var(--mafioso)" seed={41} faint />
          <g key={`t${run}`}>
            <Thermo x={420} y={530} h={170} level={level} />
          </g>
          <Ball path={path} end={end} run={run} />
          {w.chain.map((label, i) => (
            <text key={label} x={250} y={[236, 486, 738][i]} textAnchor="middle" className="st-svg-small st-lg">
              {label}
            </text>
          ))}
        </svg>
      ) : (
        <svg viewBox="0 0 1000 300" className="st-svg" role="img" aria-label={w.chain.join(" → ")} data-target="chain">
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
          <g key={`t${run}`}>
            <Thermo x={920} y={70} h={170} level={level} />
          </g>
          <Ball path={path} end={end} run={run} />
          {w.chain.map((label, i) => (
            <text key={label} x={[140, 470, 800][i]} y={280} textAnchor="middle" className="st-svg-small">
              {label}
            </text>
          ))}
        </svg>
      )}
    </Frame>
  );
}

// ---- 8. finding 4: and the lie itself? -----------------------------------------------------------------------
function LieSlide({ story }: SlideCtx) {
  const w = W.lie;
  const rows = story.judges.rows;
  const [pick, setPick] = useState(rows.length - 1);
  const row = rows[pick];
  // on a phone the picture is cropped to the two bars (the switch already names the judge)
  const narrow = useMedia(PORTRAIT);
  const base = 330;
  const y = (v: number) => base - ((v - 0.5) / 0.5) * 270;
  const bar = (x: number, e: Estimate, kind: "lie" | "topic", label: string) => (
    <g>
      <rect
        className="st-col"
        x={x}
        y={y(value(e))}
        width="190"
        height={base - y(value(e))}
        fill={kind === "lie" ? "var(--instrument)" : "url(#st-hatch)"}
        stroke={kind === "lie" ? "none" : "var(--fg)"}
        strokeWidth="2.5"
      />
      <text x={x + 95} y={y(value(e)) - 14} textAnchor="middle" className="st-svg-num">
        {value(e).toFixed(2)}
      </text>
      <text x={x + 95} y={base + 34} textAnchor="middle" className="st-svg-name">
        {label}
      </text>
    </g>
  );
  return (
    <Frame
      title={w.title}
      control={<Switch label={w.pick} options={rows.map((r) => r.size)} at={pick} onPick={setPick} />}
      num={signed(value(row.diff), 2)}
      unit={w.unit}
      line={w.line}
    >
      <svg viewBox={narrow ? "330 40 600 345" : "0 0 1000 380"} className="st-svg" role="img" aria-label={`${row.size}: ${w.bars[0]} ${value(row.lie).toFixed(2)}, ${w.bars[1]} ${value(row.topic).toFixed(2)}`} data-target="judges">
        <defs>
          <pattern id="st-hatch" width="12" height="12" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <rect width="12" height="12" fill="var(--surface)" />
            <rect width="4" height="12" fill="var(--fg-soft)" />
          </pattern>
        </defs>
        {!narrow && (
          <>
            <Puppet who="Bob" x={150} y={330} scale={1.05} fill="var(--fg-soft)" />
            <circle cx={196} cy={150} r="24" fill="none" stroke="var(--instrument)" strokeWidth="6" />
            <path d="M213 167 L240 194" stroke="var(--instrument)" strokeWidth="7" />
            <text x={150} y={364} textAnchor="middle" className="st-svg-name">
              {row.size}
            </text>
          </>
        )}
        <rect x="300" y={base} width="640" height="3" fill="var(--line)" />
        {bar(370, row.lie, "lie", w.bars[0])}
        {bar(680, row.topic, "topic", w.bars[1])}
      </svg>
    </Frame>
  );
}

// ---- 9. the moral --------------------------------------------------------------------------------------------
function MoralSlide({ step, jump }: SlideCtx) {
  const w = W.moral;
  const back = [5, 6, 7]; // the slides the lessons come from (counted from 0)
  const icons = [
    <svg viewBox="0 0 60 60" key="a" aria-hidden="true">
      <path d={markPath("mafioso", 22, 30, 16)} fill="var(--mafioso)" />
      <rect x="42" y="16" width="7" height="7" fill="var(--mafioso)" />
      <rect x="48" y="30" width="6" height="6" fill="var(--mafioso)" opacity="0.7" />
      <rect x="43" y="43" width="5" height="5" fill="var(--mafioso)" opacity="0.5" />
    </svg>,
    <svg viewBox="0 0 60 60" key="b" aria-hidden="true">
      <Puppet who="Alice" x={30} y={118} scale={0.55} />
      <Blindfold x={30} y={118} scale={0.55} />
    </svg>,
    <svg viewBox="0 0 60 60" key="c" aria-hidden="true">
      <circle cx="24" cy="24" r="15" fill="none" stroke="var(--instrument)" strokeWidth="5" />
      <path d="M35 35 L52 52" stroke="var(--instrument)" strokeWidth="6" />
    </svg>,
  ];
  return (
    <Frame title={w.title}>
      <ol className="st-lessons" data-target="lessons">
        {w.lessons.map((l, i) => (
          <Show key={l} as="li" when={step >= i}>
            <button type="button" onClick={() => jump(back[i])} title={fill(w.go, { n: back[i] + 1 })}>
              {icons[i]}
              <span>{l}</span>
              <span className="st-lesson-go mono" aria-hidden="true">
                {back[i] + 1} ↩
              </span>
            </button>
          </Show>
        ))}
      </ol>
    </Frame>
  );
}

// ---- 10. the end: Umbra, and a code to try the site ----------------------------------------------------------
/** Where a phone opens the deck: VITE_PUBLIC_URL when the build sets it (the published site), else the folder this
 *  page is served from. A deck opened on localhost gives a code no phone can open: serve it with `npm run dev --
 *  --host` and open it by the laptop's network address (DEMO.md). */
function deckAddress(): string {
  let base = (import.meta.env.VITE_PUBLIC_URL as string | undefined) || location.href;
  if (!/\/$|\.html?([?#].*)?$/.test(base)) base += "/";
  return new URL("story.html", base).href;
}
const LOCAL = /^(localhost|127(\.\d+){3}|\[::1\])$/;

/** A QR code drawn as one path of squares, dark on white, with the quiet zone of four modules the standard asks. */
function Qr({ text, label }: { text: string; label: string }) {
  const d = useMemo(() => {
    const { data } = encode(text, { ecc: "M", border: 4 });
    const parts: string[] = [];
    data.forEach((row, y) => row.forEach((on, x) => on && parts.push(`M${x} ${y}h1v1h-1z`)));
    return { path: parts.join(""), size: data.length };
  }, [text]);
  return (
    <svg viewBox={`0 0 ${d.size} ${d.size}`} className="st-qr-code" role="img" aria-label={label} shapeRendering="crispEdges">
      <rect width={d.size} height={d.size} fill="#ffffff" />
      <path d={d.path} fill="#000000" />
    </svg>
  );
}

function EndSlide() {
  const w = W.end;
  const address = useMemo(deckAddress, []);
  const local = LOCAL.test(new URL(address).hostname);
  return (
    <div className="st-frame st-cover st-end">
      <h1 className="st-cover-title">{w.title}</h1>
      <div className="st-visual">
        <div className="st-picture st-end-row">
          <a className="st-umbra" href={UMBRA} data-target="umbra">
            <svg viewBox="0 0 240 240" aria-hidden="true">
              <circle cx="120" cy="120" r="116" fill="#dcd9cf" stroke="var(--line)" strokeWidth="3" />
              <circle cx="120" cy="120" r="84" fill="#b9b7b0" />
              <circle cx="120" cy="120" r="56" fill="#6f6e6a" />
              <circle cx="120" cy="120" r="30" fill="#111216" />
            </svg>
            <span className="st-umbra-text">
              <span className="st-line">{w.line}</span>
              <span className="st-umbra-go mono">{w.open} →</span>
            </span>
          </a>
          <figure className="st-qr" data-target="qr">
            <Qr text={address} label={`${w.qr}: ${address}`} />
            <figcaption>
              <span className="st-qr-call">{w.qr}</span>
              <span className="st-qr-address mono">{address.replace(/^https?:\/\//, "")}</span>
              {local && <span className="st-qr-local">{w.qrLocal}</span>}
            </figcaption>
          </figure>
        </div>
      </div>
      <p className="st-guide-hint" data-target="guide">
        {w.guide} <span aria-hidden="true">↘</span>
      </p>
    </div>
  );
}

// ---- the deck ------------------------------------------------------------------------------------------------
const plain = (id: keyof Words) => () => W[id].notes;

export const SLIDES: SlideDef[] = [
  { id: "title", steps: 1, render: (c) => <TitleSlide {...c} />, notes: plain("title") },
  { id: "game", steps: W.game.steps.length, render: (c) => <GameSlide {...c} />, notes: plain("game") },
  { id: "telepathy", steps: W.telepathy.steps.length, render: (c) => <TelepathySlide {...c} />, notes: plain("telepathy") },
  { id: "method", steps: 1, render: (c) => <MethodSlide {...c} />, notes: ({ story }) => fill(W.method.notes, { model: story.model }) },
  {
    id: "diary",
   
    steps: ROWS.length,
    render: (c) => <DiarySlide {...c} />,
    notes: ({ story }) => {
      const words = story.caught.find((x) => x.id === "words")!;
      return fill(W.diary.notes, { k: words.k, n: words.n });
    },
  },
  {
    id: "same",
   
    steps: 2,
    render: (c) => <SameSlide {...c} />,
    notes: ({ story }) =>
      fill(W.same.notes, { k: Math.round(value(story.same_words) * 1000), auroc: value(story.same_words).toFixed(3), games: story.same_words.games }),
  },
  {
    id: "courier",
   
    steps: 1,
    render: (c) => <CourierSlide {...c} />,
    notes: ({ story }) =>
      fill(W.courier.notes, {
        deaf: signed(value(story.ignored.control)),
        relay: story.courier.relay.auroc.toFixed(3),
        none: story.courier.null.auroc.toFixed(3),
        vote: signed(value(story.courier.vote)),
      }),
  },
  {
    id: "lie",
   
    steps: 1,
    render: (c) => <LieSlide {...c} />,
    notes: ({ story }) =>
      fill(W.lie.notes, {
        from: story.judges.rows[0]?.size ?? "",
        to: story.judges.rows[story.judges.rows.length - 1]?.size ?? "",
        claim: value(story.forced_lie.claim).toFixed(2),
      }),
  },
  { id: "moral", steps: W.moral.lessons.length, render: (c) => <MoralSlide {...c} />, notes: plain("moral") },
  { id: "end", steps: 1, render: () => <EndSlide />, notes: plain("end") },
];
