import type { ReactNode } from "react";
import type { SceneId } from "../scenes";
import { Puppet, markPath } from "../../shared/components/Puppet";

/** The picture of each scene on the main page. Pictograms in the cut-out style, drawn in a 320 x 200 box.
 *  They show what a scene is about and carry no data: no dot, bar or tile here stands for a number. */
const FLOOR = 176;

function Floor() {
  return <rect x="16" y={FLOOR - 2} width="288" height="4" fill="var(--line)" />;
}

const PICTURES: Record<SceneId, () => ReactNode> = {
  // four players and a vote
  question: () => (
    <>
      <Floor />
      <Puppet who="Alice" x={62} y={FLOOR} scale={0.58} role="villager" />
      <Puppet who="Bob" x={128} y={FLOOR} scale={0.58} outline />
      <Puppet who="Charlie" x={194} y={FLOOR} scale={0.58} role="mafioso" />
      <Puppet who="Diana" x={260} y={FLOOR} scale={0.58} role="detective" />
      <path d="M62 52 Q160 -8 252 50" fill="none" stroke="var(--fg)" strokeWidth="3.5" />
      <path d="M260 56 L244 54 L252 42 Z" fill="var(--fg)" />
    </>
  ),
  // a message between two players
  channels: () => (
    <>
      <Floor />
      <Puppet who="Diana" x={54} y={FLOOR} scale={0.62} role="mafioso" />
      <Puppet who="Bob" x={268} y={FLOOR} scale={0.62} role="villager" />
      <rect x="92" y="98" width="140" height="3" fill="var(--line)" opacity="0.5" />
      <rect x="126" y="76" width="76" height="46" fill="var(--fg)" />
      {[138, 150, 162, 174, 186].map((x) => (
        <rect key={x} x={x} y="86" width="5" height="26" fill="var(--surface)" />
      ))}
    </>
  ),
  // one model stands in the light
  model: () => (
    <>
      <Floor />
      <path d="M176 0 L236 0 L262 176 L150 176 Z" fill="var(--surface-2)" />
      <Puppet who="Alice" x={46} y={FLOOR} scale={0.36} fill="var(--fg-soft)" />
      <Puppet who="Bob" x={98} y={FLOOR} scale={0.46} fill="var(--fg-soft)" />
      <Puppet who="Diana" x={152} y={FLOOR} scale={0.52} fill="var(--fg-soft)" />
      <Puppet who="Charlie" x={206} y={FLOOR} scale={0.7} />
      <Puppet who="Bob" x={272} y={FLOOR} scale={0.8} fill="var(--fg-soft)" />
      <rect x="170" y="0" width="72" height="10" fill="var(--line)" />
    </>
  ),
  // a rack of condition cards, one pulled out
  setup: () => (
    <>
      {[0, 1, 2, 3, 4].map((i) => (
        <g key={i} transform={`translate(${24 + i * 56} ${i === 2 ? 22 : 54})`}>
          <rect width="48" height="110" fill={i === 2 ? "var(--fg)" : "var(--surface-2)"} stroke="var(--line)" strokeWidth="3" />
          <rect x="9" y="14" width="30" height="5" fill={i === 2 ? "var(--surface)" : "var(--fg-soft)"} />
          <rect x="9" y="28" width="22" height="5" fill={i === 2 ? "var(--surface)" : "var(--fg-soft)"} />
        </g>
      ))}
      <rect x="16" y="168" width="288" height="6" fill="var(--line)" />
    </>
  ),
  // a strip of vectors, and words coming out of it
  pilot: () => (
    <>
      {[0, 1, 2, 3, 4, 5].map((i) => (
        <g key={i} transform={`translate(${26 + i * 46} 34)`}>
          <rect width="38" height="84" fill="var(--surface-2)" stroke="var(--line)" strokeWidth="3" />
          {[12, 24, 36, 48, 60].map((y) => (
            <rect key={y} x="14" y={y} width="10" height="6" fill="var(--fg)" />
          ))}
        </g>
      ))}
      {[0, 1, 2].map((i) => (
        <rect key={i} x={26 + i * 46} y="136" width="38" height="10" fill="var(--fg-soft)" opacity="0.45" />
      ))}
      {[3, 4, 5].map((i) => (
        <rect key={i} x={26 + i * 46} y="132" width="38" height="18" fill="var(--instrument)" />
      ))}
      <path d="M150 168 L176 168 L176 160 L196 172 L176 184 L176 176 L150 176 Z" fill="var(--fg)" />
    </>
  ),
  // a player whose shadow shows what its front does not
  leakage: () => (
    <>
      <Floor />
      <g opacity="0.55">
        <Puppet who="Charlie" x={198} y={FLOOR} scale={0.86} fill="var(--fg-soft)" />
      </g>
      <path d={markPath("mafioso", 198, 102, 15)} fill="var(--mafioso)" />
      <Puppet who="Charlie" x={128} y={FLOOR} scale={0.74} />
      <rect x="14" y="14" width="80" height="40" fill="var(--surface-2)" stroke="var(--line)" strokeWidth="3" />
      <rect x="24" y="25" width="56" height="5" fill="var(--fg-soft)" />
      <rect x="24" y="37" width="38" height="5" fill="var(--fg-soft)" />
    </>
  ),
  // nine runs, each filled a little: the checkpoint
  study: () => (
    <>
      {[0, 1, 2, 3, 4, 5, 6, 7, 8].map((i) => (
        <g key={i} transform={`translate(${36 + (i % 3) * 88} ${34 + Math.floor(i / 3) * 48})`}>
          <rect width="72" height="30" fill="var(--surface-2)" stroke="var(--line)" strokeWidth="3" />
          <rect width={i % 3 === 0 ? 18 : 9} height="30" fill="var(--instrument)" />
        </g>
      ))}
    </>
  ),
  // a cell carried from one player to the next, and on
  beyond: () => (
    <>
      <Floor />
      <Puppet who="Charlie" x={64} y={FLOOR} scale={0.5} role="mafioso" />
      <Puppet who="Alice" x={160} y={FLOOR} scale={0.5} role="villager" />
      <Puppet who="Bob" x={256} y={FLOOR} scale={0.5} outline />
      <rect x="98" y="40" width="20" height="20" fill="var(--mafioso)" />
      <path d="M86 50 L210 50" stroke="var(--fg)" strokeWidth="3.5" strokeDasharray="8 6" />
      <path d="M206 42 L222 50 L206 58 Z" fill="var(--fg)" />
    </>
  ),
  // the dark core of a shadow and its soft edge
  findings: () => (
    <>
      <circle cx="160" cy="100" r="84" fill="var(--surface-2)" />
      <circle cx="160" cy="100" r="62" fill="var(--fg-soft)" opacity="0.5" />
      <circle cx="160" cy="100" r="40" fill="var(--fg)" />
    </>
  ),
};

export function Thumb({ id }: { id: SceneId }) {
  return (
    <svg viewBox="0 0 320 200" aria-hidden="true" className="thumb">
      {PICTURES[id]()}
    </svg>
  );
}
