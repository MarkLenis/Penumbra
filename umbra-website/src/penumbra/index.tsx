import type { ReactNode } from "react";
import { Ask } from "./components/Ask";
import { Spotlight } from "./components/Spotlight";
import { TourBar } from "./components/Tour";
import { Home } from "./pages/Home";
import { ScenePage } from "./pages/ScenePage";
import { SCENES } from "./scenes";
import { StoryPage } from "./story/Story";

/** The Penumbra pages, by the data-page of their html file: the research's main page, one page per scene, and the
 *  5-minute story (story.html, a deck for a talk). */
export const PAGES: Record<string, () => ReactNode> = {
  penumbra: () => <Home />,
  story: () => <StoryPage />,
  ...Object.fromEntries(SCENES.map((s) => [s.id, () => <ScenePage id={s.id} />])),
};

/** The layers the guide puts on top of a page: the spotlight (the guide and the tours point with it), the tour's
 *  bar, the guide's drawer (a chat icon in the corner). main.tsx asks for them on every page; they show on the
 *  Penumbra pages only. The story has the guide and its pointer, not the tours: its slides are the tour. */
export function Overlays({ page }: { page: string }) {
  if (!(page in PAGES)) return null;
  return (
    <>
      <Spotlight />
      {page !== "story" && <TourBar page={page} />}
      <Ask page={page} />
    </>
  );
}
