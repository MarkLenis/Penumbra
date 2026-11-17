import { useEffect, useRef, useState } from "react";
import { RoleName, Stamp } from "../../shared/components/Bits";
import { Puppet } from "../../shared/components/Puppet";
import { content } from "../content";
import { useData } from "../data";
import { useDrag } from "../../shared/hooks/useDrag";
import { useHashCommand } from "../../shared/hooks/useHashCommand";
import { useInView } from "../../shared/hooks/useInView";
import { NARROW, useMedia } from "../../shared/hooks/useMedia";
import { useReducedMotion } from "../../shared/hooks/useReducedMotion";
import type { Game32b, PlayerName, Role } from "../types";
import "./hero.css";

const W = 800;
const H = 492;
const SCREEN = { x: 40, y: 70, w: 720, h: 360 };
const SEATS: { who: PlayerName; x: number }[] = [
  { who: "Alice", x: 148 },
  { who: "Bob", x: 316 },
  { who: "Charlie", x: 484 },
  { who: "Diana", x: 652 },
];
const SCALE = 1.75;
const MIN = 0.14;
const START = 0.36; // the light ends under the heads
const MARK_TOP = (SCREEN.y + SCREEN.h - 200 * SCALE + 101 * SCALE - SCREEN.y) / SCREEN.h; // where the role marks begin
const MARK_BOTTOM = (SCREEN.y + SCREEN.h - 200 * SCALE + 127 * SCALE - SCREEN.y) / SCREEN.h;

const t = content.hero;

/** The opening figure: four players behind a screen, and a light the reader opens. Narrow light shows the
 *  heads (the words); wide light reaches the role marks cut into the puppets. An illustration, no data: the
 *  roles are those of the game in scene 1. */
export function Hero() {
  const { data } = useData<Game32b>("game_32b");
  const roles: Partial<Record<PlayerName, Role>> = Object.fromEntries((data?.players ?? []).map((p) => [p.name, p.role]));
  const [open, setOpen] = useState(START);
  const touched = useRef(false);
  const svg = useRef<SVGSVGElement | null>(null);
  const reduced = useReducedMotion();
  const grip = useMedia(NARROW) ? 1.8 : 1; // the handle, larger on a phone
  const finger = useMedia("(pointer: coarse)");
  const [figure, seen] = useInView<HTMLElement>(0.5);

  const clamp = (v: number) => Math.min(1, Math.max(MIN, v));
  useHashCommand("light", (v) => {
    touched.current = true;
    setOpen(clamp(Number(v) / 100));
  });
  const drag = useDrag({
    track: () => svg.current,
    onDrag: ({ fy }) => {
      touched.current = true;
      setOpen(clamp((fy * H - SCREEN.y) / SCREEN.h));
    },
  });

  // One nudge of the light when the figure comes into view, to show that it moves. Not a loop.
  useEffect(() => {
    if (!seen || reduced || touched.current) return;
    let frame = 0;
    const t0 = performance.now();
    const tick = (now: number) => {
      const p = Math.min(1, (now - t0) / 1500);
      if (touched.current) return;
      setOpen(START + 0.16 * Math.sin(p * Math.PI));
      if (p < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [seen, reduced]);

  const litH = SCREEN.h * open;
  const edge = SCREEN.y + litH;
  const state = open >= MARK_BOTTOM - 0.01 ? "wide" : open >= MARK_TOP ? "middle" : "narrow";
  const floor = SCREEN.y + SCREEN.h;

  return (
    <header className="block hero zone-light" data-dusk="0">
      <div className="wide">
        <p className="scene">{t.kicker}</p>
        <h1 className="hero-title">{t.title}</h1>
        <div className="hero-text">
          <p className="lede">{t.lede}</p>
          <p>{t.questions}</p>
        </div>

        <figure className="figure" ref={figure}>
          <div className="hero-stage" data-target="light">
            <svg ref={svg} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={t.figureLabel}>
              <defs>
                <clipPath id="hero-lit">
                  <rect x={SCREEN.x} y={SCREEN.y} width={SCREEN.w} height={litH} />
                </clipPath>
                <clipPath id="hero-unlit">
                  <rect x={SCREEN.x} y={edge} width={SCREEN.w} height={SCREEN.h - litH} />
                </clipPath>
              </defs>

              {/* the lamp: a batten of lights above the screen, with its shade */}
              <g fill="var(--line)">
                <rect x="150" y="0" width="3" height="26" />
                <rect x="647" y="0" width="3" height="26" />
                <path d="M96 26 L704 26 L716 50 L84 50 Z" />
                <path d={`M84 50 L716 50 L${716 + 10 * open} ${56 + 8 * open} L${84 - 10 * open} ${56 + 8 * open} Z`} opacity="0.55" />
              </g>
              {[180, 290, 400, 510, 620].map((cx) => (
                <rect key={cx} x={cx - 16} y="44" width="32" height="8" fill="var(--surface)" />
              ))}

              {/* the screen: lit above the edge, dark below it */}
              <rect x={SCREEN.x} y={SCREEN.y} width={SCREEN.w} height={SCREEN.h} fill="var(--unlit)" />
              <rect x={SCREEN.x} y={SCREEN.y} width={SCREEN.w} height={litH} fill="var(--surface)" />

              {/* below the edge the players are there, but nothing of them passes */}
              <g clipPath="url(#hero-unlit)" opacity="0.5">
                {SEATS.map((s) => (
                  <Puppet key={s.who} who={s.who} x={s.x} y={floor} scale={SCALE} fill="var(--unlit-fg)" style={{ opacity: 0.28 }} />
                ))}
              </g>
              <g clipPath="url(#hero-lit)">
                {SEATS.map((s) => (
                  <Puppet key={s.who} who={s.who} x={s.x} y={floor} scale={SCALE} role={roles[s.who] ?? null} />
                ))}
              </g>

              <rect x={SCREEN.x} y={SCREEN.y} width={SCREEN.w} height={SCREEN.h} fill="none" stroke="var(--line)" strokeWidth="3" />

              {/* the edge of the light, and its handle */}
              <g className="hero-edge" data-focus={undefined}>
                <rect x={SCREEN.x} y={edge - 2} width={SCREEN.w} height="4" fill="var(--line)" />
                <g transform={`translate(${SCREEN.x + SCREEN.w - 31 * grip} ${Math.min(edge - 17 * grip, floor - 34 * grip - 4)}) scale(${grip})`}>
                  <rect className="hero-handle" width="62" height="34" fill="var(--surface)" stroke="var(--line)" strokeWidth="3" />
                  <path d="M31 6 L39 14 L23 14 Z M31 28 L39 20 L23 20 Z" fill="var(--line)" />
                </g>
              </g>

              {/* names under the screen; the role is written out only when the light has reached its mark */}
              {SEATS.map((s) => {
                const role = roles[s.who];
                return (
                  <g key={s.who} transform={`translate(${s.x} ${floor + 28})`} textAnchor="middle">
                    <text className="hero-name" y="0">
                      {s.who}
                    </text>
                    {role && (
                      <text className="hero-role" y="0" dy="1.4em" fill={`var(--${role})`} opacity={state === "wide" ? 1 : 0}>
                        {content.roles[role]}
                      </text>
                    )}
                  </g>
                );
              })}
            </svg>
            {/* The grab area is an HTML element: browsers do not honour touch-action on shapes inside an svg.
                With a mouse it covers the whole screen. Under a finger it is a band along the edge of the light,
                so that a touch anywhere else on the stage still scrolls the page. */}
            <div
              className="hero-hit"
              style={
                finger
                  ? { left: `${(SCREEN.x / W) * 100}%`, width: `${(SCREEN.w / W) * 100}%`, top: `calc(${(edge / H) * 100}% - 30px)`, height: "60px" }
                  : { left: `${(SCREEN.x / W) * 100}%`, width: `${(SCREEN.w / W) * 100}%`, top: `${((SCREEN.y - 20) / H) * 100}%`, height: `${((SCREEN.h + 30) / H) * 100}%` }
              }
              {...drag}
            />
          </div>

          <div className="hero-rail">
            <span className="mono">{t.railNarrow}</span>
            <input
              className="scrub"
              type="range"
              min={Math.round(MIN * 100)}
              max={100}
              value={Math.round(open * 100)}
              aria-label={t.control}
              aria-valuetext={t[state]}
              onChange={(e) => {
                touched.current = true;
                setOpen(clamp(Number(e.target.value) / 100));
              }}
            />
            <span className="mono">{t.railWide}</span>
          </div>

          <p className="hero-state" aria-live="polite">
            {t[state]}
            {state === "wide" && data && (
              <span className="hero-legend">
                {(["mafioso", "detective", "villager"] as const).map((r) => (
                  <RoleName key={r} role={r} />
                ))}
              </span>
            )}
          </p>

          <figcaption>
            <Stamp kind="illustration" />
            <span>{t.caption}</span>
          </figcaption>
        </figure>
      </div>
    </header>
  );
}
