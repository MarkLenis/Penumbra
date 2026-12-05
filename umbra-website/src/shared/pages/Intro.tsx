import { Stamp } from "../components/Bits";
import { Navbar } from "../components/Navbar";
import { Puppet } from "../components/Puppet";
import { content } from "../content";
import { PENUMBRA, STORY, UMBRA } from "../links";
import "./intro.css";

const t = content.intro;

/** The start of the site: what the project is, and the two ways in. Penumbra, the soft edge of a shadow, is the
 *  research; Umbra, its dark core, is the product. */
export function Intro() {
  return (
    <div className="intro zone-light" data-dusk="0">
      <Navbar area="intro" page="intro" />
      <main className="block">
        <div className="wide">
          <p className="scene">{t.kicker}</p>
          <h1 className="intro-title">
            <span>{content.pages.penumbra.title}</span>
            <span className="intro-umbra">{content.pages.umbra.title}</span>
          </h1>
          <p className="lede intro-lede">{t.lede}</p>
          <a className="intro-story mono" href={STORY} data-target="door:story">
            {t.story} →
          </a>

          <div className="intro-doors">
            <a className="intro-door zone-light panel" href={PENUMBRA} data-target="door:penumbra">
              <svg viewBox="0 0 240 150" aria-hidden="true" className="intro-pic">
                <rect x="0" y="0" width="240" height="150" fill="var(--surface-2)" />
                <path d="M84 0 L156 0 L196 150 L44 150 Z" fill="var(--surface)" />
                <rect x="20" y="138" width="200" height="4" fill="var(--line)" />
                <Puppet who="Charlie" x={120} y={140} scale={0.62} role="mafioso" />
              </svg>
              <p className="intro-kind mono">{t.penumbra.kind}</p>
              <h2>{t.penumbra.name}</h2>
              <p>{t.penumbra.text}</p>
              <span className="intro-go mono">{t.penumbra.go} →</span>
            </a>
            <a className="intro-door zone-dark panel" href={UMBRA} data-target="door:umbra">
              <svg viewBox="0 0 240 150" aria-hidden="true" className="intro-pic">
                <rect x="0" y="0" width="240" height="150" fill="#eceae3" />
                <circle cx="120" cy="75" r="62" fill="#b9b7b0" />
                <circle cx="120" cy="75" r="44" fill="#6f6e6a" />
                <circle cx="120" cy="75" r="27" fill="#111216" />
              </svg>
              <p className="intro-kind mono">{t.umbra.kind}</p>
              <h2>{t.umbra.name}</h2>
              <p>{t.umbra.text}</p>
              <span className="intro-go mono">
                {t.umbra.go} → <Stamp kind="setup">{t.state}</Stamp>
              </span>
            </a>
          </div>
        </div>
      </main>
    </div>
  );
}
