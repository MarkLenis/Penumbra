import type { ReactNode } from "react";
import { Stamp } from "../../shared/components/Bits";
import { content, fill } from "../content";
import { sceneOf } from "../scenes";
import type { SceneId } from "../scenes";

type StampKind = keyof typeof content.stamps;

/** The section of one scene: its place between paper and ink, and the token set that reads there. A second
 *  section of the same scene (part) carries no id, so the page keeps one anchor per scene. */
export function Scene({ id, part, children }: { id: SceneId; part?: boolean; children: ReactNode }) {
  const s = sceneOf(id);
  return (
    <section className={`block ${s.zone}`} data-dusk={s.dusk} id={part ? undefined : id}>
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

/** The words of a scene before its figure: the claim, at most three beats, and the one thing to take away.
 *  slots fill {name} in the key line with numbers from the scene's data. */
export function SceneIntro({ id, slots }: { id: SceneId; slots?: Record<string, string | number> }) {
  const s = sceneOf(id);
  const words = content.scenes[id] as { claim: string; beats: string[]; key: string };
  return (
    <div className="col scene-intro">
      <SceneHead id={id} />
      <p className="lede">{words.claim}</p>
      {words.beats.length > 0 && (
        <ul className="beats">
          {words.beats.map((b) => (
            <li key={b}>{b}</li>
          ))}
        </ul>
      )}
      <p className="key" data-target="key">
        <span className="key-mark mono">{content.frame.key}</span> {slots ? fill(words.key, slots) : words.key}
      </p>
      <p className="scene-stamps">
        {s.stamps.map((k) => (
          <Stamp key={k} kind={k as StampKind} />
        ))}
      </p>
    </div>
  );
}

/** The heading of a second part of a scene. */
export function PartHead({ title, lede }: { title: string; lede?: string }) {
  return (
    <div className="col">
      <h2 className="part-title">{title}</h2>
      {lede && <p>{lede}</p>}
    </div>
  );
}
