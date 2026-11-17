import { useEffect } from "react";
import type { ComponentType } from "react";
import { Block1Game } from "../blocks/Block1Game";
import { Block2Notebooks } from "../blocks/Block2Notebooks";
import { Block3Models } from "../blocks/Block3Models";
import { Block4Prompts } from "../blocks/Block4Prompts";
import { Block5Channels } from "../blocks/Block5Channels";
import { Block6FirstGames } from "../blocks/Block6FirstGames";
import { Block7LatentLie } from "../blocks/Block7LatentLie";
import { Block8Study } from "../blocks/Block8Study";
import { Block9Limits } from "../blocks/Block9Limits";
import { Navbar } from "../../shared/components/Navbar";
import { SceneNav } from "../components/SceneNav";
import { content } from "../content";
import { useDusk } from "../../shared/hooks/useDusk";
import { ALL_SCENES, PENUMBRA, sceneOf } from "../scenes";
import type { SceneId } from "../scenes";
import "./scene.css";

const BLOCKS: Record<SceneId, ComponentType> = {
  game: Block1Game,
  notebooks: Block2Notebooks,
  model: Block3Models,
  prompt: Block4Prompts,
  channels: Block5Channels,
  "first-games": Block6FirstGames,
  "latent-lie": Block7LatentLie,
  study: Block8Study,
  limits: Block9Limits,
};

const t = content.nav;

/** The page of one scene: a bar to the main page and to every scene, the scene, and the way on. */
export function ScenePage({ id }: { id: SceneId }) {
  useDusk();
  const scene = sceneOf(id);
  const Block = BLOCKS[id];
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
        <Block />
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
