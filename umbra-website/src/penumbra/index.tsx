import type { ReactNode } from "react";
import { Ask } from "./components/Ask";
import { Spotlight } from "./components/Spotlight";
import { TourBar } from "./components/Tour";
import { Home } from "./pages/Home";
import { ScenePage } from "./pages/ScenePage";
import { SCENES } from "./scenes";

/** The Penumbra pages, by the data-page of their html file: the research's main page and one page per scene. */
export const PAGES: Record<string, () => ReactNode> = {
  penumbra: () => <Home />,
  ...Object.fromEntries(SCENES.map((s) => [s.id, () => <ScenePage id={s.id} />])),
};

/** The layers the guide puts on top of a page: the spotlight (the guide and the tours point with it), the tour's
 *  bar, the guide's drawer. main.tsx puts them on every page of the site. */
export function Overlays({ page }: { page: string }) {
  return (
    <>
      <Spotlight />
      <TourBar page={page} />
      <Ask page={page} />
    </>
  );
}
