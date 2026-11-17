import "@fontsource-variable/big-shoulders";
import "@fontsource-variable/atkinson-hyperlegible-next";
import "@fontsource-variable/atkinson-hyperlegible-mono";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { Ask } from "./components/Ask";
import { Spotlight } from "./components/Spotlight";
import { TourBar } from "./components/Tour";
import { Home } from "./pages/Home";
import { Intro } from "./pages/Intro";
import { ScenePage } from "./pages/ScenePage";
import { Umbra } from "./pages/Umbra";
import { AuditPage } from "./umbra/AuditPage";
import { UmbraApp } from "./umbra/app/App";
import { SCENES } from "./scenes";
import type { SceneId } from "./scenes";
import "./theme/tokens.css";
import "./theme/global.css";

// Every page of the site loads this file; <html data-page> says which page it is.
const page = document.documentElement.dataset.page ?? "intro";
const scene = SCENES.find((s) => s.id === page)?.id as SceneId | undefined;

function Page() {
  if (scene) return <ScenePage id={scene} />;
  if (page === "penumbra") return <Home />;
  if (page === "umbra") return <Umbra />;
  if (page === "umbra-audit") return <AuditPage />;
  if (page === "umbra-app") return <UmbraApp />;
  return <Intro />;
}

// The layers on top of every page: the spotlight (the guide and the tours point with it), the tour's bar, the guide.
createRoot(document.getElementById("root") as HTMLElement).render(
  <StrictMode>
    <Page />
    {page !== "umbra-app" && (
      <>
        <Spotlight />
        <TourBar page={page} />
        <Ask page={page} />
      </>
    )}
  </StrictMode>,
);
