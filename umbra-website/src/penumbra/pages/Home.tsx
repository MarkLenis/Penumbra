import { Hero } from "../blocks/Hero";
import { Navbar } from "../../shared/components/Navbar";
import { TourList } from "../components/Tour";
import { Interval } from "../blocks/Interval";
import { Stamp } from "../../shared/components/Bits";
import { Thumb } from "../components/Thumbs";
import { content, fill } from "../content";
import { useDusk } from "../../shared/hooks/useDusk";
import { ALL_SCENES } from "../scenes";
import type { SceneInfo } from "../scenes";
import "./home.css";

const t = content.home;
type StampKind = keyof typeof content.stamps;

/** One scene on the main page: its picture, its title and what it is about. The whole block is the link. */
function Door({ scene, flip }: { scene: SceneInfo; flip: boolean }) {
  return (
    <li>
      <a className="door" href={scene.href} data-flip={flip} data-target={`door:${scene.id}`}>
        <div className="door-pic panel">
          <Thumb id={scene.id} />
        </div>
        <div className="door-text">
          <p className="door-no mono">{fill(content.common.scene, { n: scene.no })}</p>
          <h3>{scene.title}</h3>
          <p>{scene.description}</p>
          <p className="door-meta">
            {scene.stamps.map((kind) => (
              <Stamp key={kind} kind={kind as StampKind} />
            ))}
            <span className="door-go mono">{content.nav.open} →</span>
          </p>
        </div>
      </a>
    </li>
  );
}

/** The Penumbra page (the research): the opening, then the nine scenes as blocks. The scenes of the light half come before the
 *  interval, those of the dark half after it. */
export function Home() {
  useDusk();
  const light = ALL_SCENES.filter((s) => s.zone === "zone-light");
  const dark = ALL_SCENES.filter((s) => s.zone === "zone-dark");
  return (
    <main>
      <div className="zone-light">
        <Navbar area="penumbra" page="penumbra" />
      </div>
      <Hero />
      <section className="block zone-light" data-dusk="0.12" id="programme">
        <div className="wide">
          <p className="scene">{t.scene}</p>
          <h2>{t.title}</h2>
          <aside className="home-sofar" data-target="sofar">
            <p className="kicker">{t.sofarTitle}</p>
            <p>{t.sofar}</p>
          </aside>
          <p className="lede home-intro">{t.intro}</p>
          <div className="home-help">
            <details>
              <summary>{t.glossaryTitle}</summary>
              <dl className="home-glossary">
                {t.glossary.map(([term, def]) => (
                  <div key={term}>
                    <dt>{term}</dt>
                    <dd>{def}</dd>
                  </div>
                ))}
              </dl>
            </details>
            <details>
              <summary>{t.legendTitle}</summary>
              <ul className="home-legend">
                {(Object.entries(t.legend) as [StampKind, string][]).map(([kind, what]) => (
                  <li key={kind}>
                    <Stamp kind={kind} /> {what}
                  </li>
                ))}
              </ul>
            </details>
          </div>
          <TourList />
          <ol className="doors">
            {light.map((s, i) => (
              <Door key={s.id} scene={s} flip={i % 2 === 1} />
            ))}
          </ol>
        </div>
      </section>
      <Interval />
      <section className="block zone-dark" data-dusk="1" id="programme-2">
        <div className="wide">
          <p className="scene">{t.second}</p>
          <p className="lede home-intro">{t.secondIntro}</p>
          <ol className="doors" start={light.length + 1}>
            {dark.map((s, i) => (
              <Door key={s.id} scene={s} flip={(i + light.length) % 2 === 1} />
            ))}
          </ol>
          <p className="home-foot">{t.footer}</p>
        </div>
      </section>
    </main>
  );
}
