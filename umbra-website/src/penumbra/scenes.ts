import { content } from "./content";

/** The nine scenes in reading order. Each has its own page (<id>.html) and a block on the main page.
 *  dusk is where the scene rests between paper (0) and ink (1): scenes 1-4 (the game and the method) in the light
 *  half, 5-9 (the 32B study) in the dark. */
export const SCENES = [
  { id: "question", dusk: 0.05 },
  { id: "channels", dusk: 0.1 },
  { id: "model", dusk: 0.15 },
  { id: "setup", dusk: 0.22 },
  { id: "pilot", dusk: 0.78 },
  { id: "leakage", dusk: 0.84 },
  { id: "study", dusk: 0.9 },
  { id: "beyond", dusk: 0.95 },
  { id: "findings", dusk: 1 },
] as const;

export type SceneId = (typeof SCENES)[number]["id"];

export interface SceneInfo {
  id: SceneId;
  no: number;
  dusk: number;
  zone: "zone-light" | "zone-dark";
  href: string;
  title: string;
  description: string;
  stamps: string[];
}

export function sceneOf(id: SceneId): SceneInfo {
  const i = SCENES.findIndex((s) => s.id === id);
  const s = SCENES[i];
  const words = content.scenes[id];
  return {
    id,
    no: i + 1,
    dusk: s.dusk,
    zone: s.dusk < 0.5 ? "zone-light" : "zone-dark",
    href: `./${id}.html`,
    title: words.title,
    description: words.description,
    stamps: words.stamps,
  };
}

export const ALL_SCENES: SceneInfo[] = SCENES.map((s) => sceneOf(s.id));
/** The links to the other pages live in src/shared/links.ts; they are re-exported here for the scenes' code. */
export { INTRO, PENUMBRA, UMBRA, hrefOf } from "../shared/links";

/** Scene pages of earlier versions of the site and where they went. Their html files redirect. */
export const MOVED: Record<string, SceneId> = {
  game: "question",
  notebooks: "question",
  prompt: "model",
  "first-games": "pilot",
  "latent-lie": "leakage",
  limits: "findings",
};
