import "@fontsource-variable/big-shoulders";
import "@fontsource-variable/atkinson-hyperlegible-next";
import "@fontsource-variable/atkinson-hyperlegible-mono";
import { StrictMode } from "react";
import type { ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { Overlays, PAGES as PENUMBRA_PAGES } from "./penumbra";
import { Intro } from "./shared/pages/Intro";
import "./shared/theme/tokens.css";
import "./shared/theme/global.css";
import { PAGES as UMBRA_PAGES } from "./umbra";

// Every page of the site loads this file; <html data-page> says which page it is. Each area lists its own pages
// (src/penumbra/index.tsx, src/umbra/index.tsx), so a new page touches only its area and its html file.
const PAGES: Record<string, () => ReactNode> = { intro: () => <Intro />, ...PENUMBRA_PAGES, ...UMBRA_PAGES };
const page = document.documentElement.dataset.page ?? "intro";
const Page = PAGES[page] ?? PAGES.intro;

createRoot(document.getElementById("root") as HTMLElement).render(
  <StrictMode>
    <Page />
    <Overlays page={page} />
  </StrictMode>,
);
