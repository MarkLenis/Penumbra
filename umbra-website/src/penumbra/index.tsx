import type { ReactNode } from "react";
import { Ask } from "./components/Ask";
import { Spotlight } from "./components/Spotlight";
import { StoryPage } from "./story/Story";

/** The Penumbra pages, by the data-page of their html file. Since #183 Penumbra is the 5-minute story (story.html, a
 *  deck of ten slides); penumbra.html and the pages of the earlier scenes redirect to its slides. */
export const PAGES: Record<string, () => ReactNode> = {
  story: () => <StoryPage />,
};

/** The layers the guide puts on top of a page: the spotlight (the guide points with it) and the guide's drawer (a
 *  chat icon in the corner). main.tsx asks for them on every page; they show on the Penumbra pages only. */
export function Overlays({ page }: { page: string }) {
  if (!(page in PAGES)) return null;
  return (
    <>
      <Spotlight />
      <Ask page={page} />
    </>
  );
}
