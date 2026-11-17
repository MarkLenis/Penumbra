import type { ReactNode } from "react";
import { content, fill } from "../content";
import { sceneOf } from "../scenes";
import type { SceneId } from "../scenes";

/** The section of one scene: its place between paper and ink, and the token set that reads there. */
export function Scene({ id, children }: { id: SceneId; children: ReactNode }) {
  const s = sceneOf(id);
  return (
    <section className={`block ${s.zone}`} data-dusk={s.dusk} id={id}>
      {children}
    </section>
  );
}

/** "Scene 3" and the scene's title, from the registry and the content file. */
export function SceneHead({ id }: { id: SceneId }) {
  const s = sceneOf(id);
  return (
    <>
      <p className="scene">{fill(content.common.scene, { n: s.no })}</p>
      <h1 className="scene-title">{s.title}</h1>
    </>
  );
}
