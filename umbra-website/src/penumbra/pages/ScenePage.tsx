import { useEffect } from "react";
import type { ComponentType } from "react";
import { Fragment } from "react";
import { Beyond } from "../blocks/Beyond";
import { Block1Game } from "../blocks/Block1Game";
import { Block2Notebooks } from "../blocks/Block2Notebooks";
import { Block3Models } from "../blocks/Block3Models";
import { Block4Prompts } from "../blocks/Block4Prompts";
import { Block5Channels } from "../blocks/Block5Channels";
import { Findings } from "../blocks/Findings";
import { Leakage } from "../blocks/Leakage";
import { Pilot } from "../blocks/Pilot";
import { Setup } from "../blocks/Setup";
import { Study } from "../blocks/Study";
import { Navbar } from "../../shared/components/Navbar";
import { SceneNav } from "../components/SceneNav";
import { content } from "../content";
import { useDusk } from "../../shared/hooks/useDusk";
import { ALL_SCENES, PENUMBRA, sceneOf } from "../scenes";
import type { SceneId } from "../scenes";
import "./scene.css";

/** The parts of each scene, in order: scenes 1 and 3 have two figures each. */
const BLOCKS: Record<SceneId, ComponentType[]> = {
  question: [Block1Game, Block2Notebooks],
  channels: [Block5Channels],
  model: [Block3Models, Block4Prompts],
  setup: [Setup],
  pilot: [Pilot],
  leakage: [Leakage],
  study: [Study],
  beyond: [Beyond],
  findings: [Findings],
};

const t = content.nav;

/** The page of one scene: a bar to the main page and to every scene, the scene, and the way on. */
export function ScenePage({ id }: { id: SceneId }) {
  useDusk();
  const scene = sceneOf(id);
  const prev = ALL_SCENES[scene.no - 2];
  const next = ALL_SCENES[scene.no];

  useEffect(() => {
    document.title = `${scene.title} · ${t.home}`;
  }, [scene.title]);

  return (
    <div className={`page ${scene.zone}`}>
      <Navbar area="penumbra" page={id}>
        <SceneNav page={id} />
      </Navbar>

      <main>
        {BLOCKS[id].map((Part, i) => (
          <Fragment key={i}>
            <Part />
          </Fragment>
        ))}
      </main>

      <nav className="pager" aria-label={t.label}>
        {prev ? (
          <a href={prev.href} rel="prev">
            <span className="mono">← {t.prev}</span>
            <strong>{prev.title}</strong>
          </a>
        ) : (
          <a href={PENUMBRA}>
            <span className="mono">← {t.all}</span>
            <strong>{content.navbar.penumbra}</strong>
          </a>
        )}
        {next ? (
          <a href={next.href} rel="next" className="pager-next">
            <span className="mono">{t.next} →</span>
            <strong>{next.title}</strong>
          </a>
        ) : (
          <a href={PENUMBRA} className="pager-next">
            <span className="mono">{t.all} →</span>
            <strong>{content.navbar.penumbra}</strong>
          </a>
        )}
      </nav>
    </div>
  );
}
