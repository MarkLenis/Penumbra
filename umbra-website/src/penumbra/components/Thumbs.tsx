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
  game: () => (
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
  // a spoken line, and a curtain half drawn over the notes behind it
  notebooks: () => (
    <>
      <rect x="28" y="30" width="264" height="140" fill="var(--surface-2)" stroke="var(--line)" strokeWidth="3" />
      {[58, 80, 102, 124, 146].map((y) => (
        <rect key={y} x="176" y={y} width={y === 146 ? 60 : 96} height="5" fill="var(--fg-soft)" />
      ))}
      <path d={markPath("mafioso", 190, 46, 9)} fill="var(--mafioso)" />
      <rect x="28" y="30" width="134" height="140" fill="var(--fg)" />
      {[62, 86, 110].map((y) => (
        <rect key={y} x="46" y={y} width={y === 110 ? 62 : 98} height="7" fill="var(--surface)" />
      ))}
      <rect x="158" y="22" width="8" height="156" fill="var(--line)" />
      <rect x="146" y="88" width="32" height="24" fill="var(--surface)" stroke="var(--line)" strokeWidth="3" />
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
  // a sheet of rules with one line marked
  prompt: () => (
    <>
      <rect x="96" y="20" width="196" height="160" fill="var(--surface-2)" stroke="var(--line)" strokeWidth="3" />
      {[44, 66, 88, 132, 154].map((y) => (
        <rect key={y} x="116" y={y} width={y === 154 ? 90 : 156} height="6" fill="var(--fg-soft)" />
      ))}
      <rect x="108" y="102" width="172" height="18" fill="var(--mafioso)" />
      <rect x="116" y="108" width="130" height="6" fill="var(--surface)" />
      <Puppet who="Charlie" x={52} y={FLOOR + 4} scale={0.62} role="mafioso" />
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
  // a strip of vectors, and words coming out of it
  "first-games": () => (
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
  "latent-lie": () => (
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
  // a rack of condition cards, one pulled out
  study: () => (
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
  // the dark core of a shadow and its soft edge
  limits: () => (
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
