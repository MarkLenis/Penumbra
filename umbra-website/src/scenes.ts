import { content } from "./content";

/** The nine scenes in reading order. Each has its own page (<id>.html) and a block on the main page.
 *  dusk is where the scene rests between paper (0) and ink (1): scenes 1-5 in the light half, 6-9 in the dark. */
export const SCENES = [
  { id: "game", dusk: 0.05 },
  { id: "notebooks", dusk: 0.09 },
  { id: "model", dusk: 0.13 },
  { id: "prompt", dusk: 0.18 },
  { id: "channels", dusk: 0.24 },
  { id: "first-games", dusk: 0.8 },
  { id: "latent-lie", dusk: 0.86 },
  { id: "study", dusk: 0.93 },
  { id: "limits", dusk: 1 },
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
/** The pages that are not scenes. "intro" is index.html: the start of the site. */
export const INTRO = "./index.html";
export const PENUMBRA = "./penumbra.html";
export const UMBRA = "./umbra.html";
export const PAGES = ["intro", "penumbra", "umbra"] as const;
export type PageId = (typeof PAGES)[number] | SceneId;

/** The file of a page, as links write it. */
export function hrefOf(page: string): string {
  return page === "intro" ? INTRO : `./${page}.html`;
}
