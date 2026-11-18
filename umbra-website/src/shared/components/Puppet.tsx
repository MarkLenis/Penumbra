import type { CSSProperties } from "react";
import type { PlayerName, Role } from "../types";

/** The four players as flat shadow-theatre cut-outs on a rod. Each name has its own outline, so a player is
 *  recognised by shape and not only by colour. Drawn in a 100 x 200 box with the foot of the rod at (50, 200). */
const TOPS: Record<PlayerName, string> = {
  // hair in a bun
  Alice: "M50 6 a9 9 0 1 1 -0.1 0 Z M29 46 C29 28 38 22 50 22 C62 22 71 28 71 46 C71 58 62 66 50 66 C38 66 29 58 29 46 Z",
  // flat cap with a peak
  Bob: "M27 34 C30 18 44 13 56 15 C66 17 72 24 73 31 L86 35 L85 40 L27 40 Z M30 46 C30 40 31 38 32 36 L69 36 C70 39 71 42 71 46 C71 58 62 66 50 66 C38 66 30 58 30 46 Z",
  // brimmed hat
  Charlie: "M36 30 L39 8 L61 8 L64 30 Z M20 30 L80 30 L82 37 L18 37 Z M30 47 C30 42 31 39 32 36 L68 36 C69 39 70 42 70 47 C70 58 62 66 50 66 C38 66 30 58 30 47 Z",
  // long hair to the shoulders
  Diana: "M24 88 L26 44 C26 26 37 18 50 18 C63 18 74 26 74 44 L76 88 Z M31 46 C31 34 39 26 50 26 C61 26 69 34 69 46 C69 58 61 66 50 66 C39 66 31 58 31 46 Z",
};

const BODIES: Record<PlayerName, string> = {
  Alice: "M44 62 L56 62 L57 72 C68 73 76 76 80 82 L94 168 L6 168 L20 82 C24 76 32 73 43 72 Z",
  Bob: "M43 62 L57 62 L58 72 C70 72 80 75 84 82 L84 168 L16 168 L16 82 C20 75 30 72 42 72 Z",
  Charlie: "M44 62 L56 62 L57 71 L72 74 C80 76 84 80 85 86 L90 168 L10 168 L15 86 C16 80 20 76 28 74 L43 71 Z",
  Diana: "M45 62 L55 62 L56 72 C66 73 73 76 76 82 L88 150 L98 168 L2 168 L12 150 L24 82 C27 76 34 73 44 72 Z",
};

const ROD = "M48.5 168 L51.5 168 L51.5 200 L48.5 200 Z";

export function markPath(role: Role, cx = 50, cy = 114, r = 13): string {
  if (role === "mafioso") return `M${cx} ${cy - r} L${cx + r} ${cy} L${cx} ${cy + r} L${cx - r} ${cy} Z`;
  if (role === "detective") return `M${cx - r} ${cy} a${r} ${r} 0 1 0 ${2 * r} 0 a${r} ${r} 0 1 0 ${-2 * r} 0 Z`;
  const s = r * 0.86;
  return `M${cx - s} ${cy - s} L${cx + s} ${cy - s} L${cx + s} ${cy + s} L${cx - s} ${cy + s} Z`;
}

interface PuppetProps {
  who: PlayerName;
  /** foot of the rod, in the coordinates of the surrounding svg */
  x: number;
  y: number;
  scale?: number;
  /** when given, the role mark is cut into the chest and shows the role's colour */
  role?: Role | null;
  fill?: string;
  /** lying on the floor: killed in the night */
  fallen?: boolean;
  lift?: number;
  outline?: boolean;
  style?: CSSProperties;
}

export function Puppet({ who, x, y, scale = 1, role, fill = "var(--puppet)", fallen, lift = 0, outline, style }: PuppetProps) {
  // a CSS transform (not the svg attribute), so that moves and falls are transitions in every browser
  const turn = fallen ? " translate(50px, 196px) rotate(84deg) translate(-50px, -196px)" : "";
  return (
    <g
      style={{
        transform: `translate(${x - 50 * scale}px, ${y - 200 * scale - lift}px) scale(${scale})${turn}`,
        transformOrigin: "0 0",
        transition: "transform 420ms cubic-bezier(.2,.8,.2,1)",
        ...style,
      }}
    >
      <g
        fill={outline ? "var(--surface-2)" : fill}
        stroke={outline ? "var(--line)" : "none"}
        strokeWidth={outline ? 1.5 : 0}
        strokeDasharray={outline ? "4 3" : undefined}
      >
        <path d={ROD} />
        <path d={BODIES[who]} />
        <path d={TOPS[who]} />
      </g>
      {role && !outline && <path d={markPath(role)} fill={`var(--${role})`} stroke="var(--surface)" strokeWidth={2.5} />}
    </g>
  );
}

/** The role's shape as a small inline mark, for running text and labels: colour is never the only cue. */
export function RoleMark({ role, size = 12 }: { role: Role; size?: number }) {
  return (
    <svg viewBox="0 0 28 28" width={size} height={size} aria-hidden="true" style={{ display: "inline-block", verticalAlign: "baseline" }}>
      <path d={markPath(role, 14, 14, 13)} fill={`var(--${role})`} />
    </svg>
  );
}
