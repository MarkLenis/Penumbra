import "@fontsource-variable/geist";
import "@fontsource-variable/geist-mono";
import { useCallback, useEffect, useMemo, useState } from "react";
import { AppContext, readHash, writeHash, type App, type AppState, type Modal } from "./context";
import { useWorkspace } from "./data";
import { ImportModal } from "./modals/ImportModal";
import { NewCheck } from "./modals/NewCheck";
import { Palette } from "./modals/Palette";
import type { Tab } from "./model";
import { RunScreen } from "./run/RunScreen";
import { Connect } from "./screens/Connect";
import { Message } from "./screens/Message";
import { Overview } from "./screens/Overview";
import { Readers } from "./screens/Readers";
import { Reports } from "./screens/Reports";
import { Runs } from "./screens/Runs";
import { Settings } from "./screens/Settings";
import { Sidebar } from "./Sidebar";
import "./chain.css";

/** Umbra's app (umbra-app.html): the "Umbra Chain v2" design. A run is a chain of places; pick a place and check what
 *  readers read there, or protect it with a mask. Talks to `umbra serve` on this machine, else shows recorded runs. */
export function UmbraApp() {
  const [st, setSt] = useState<AppState>(readHash);
  const [modal, setModal] = useState<Modal>(null);
  const [mobileNav, setMobileNav] = useState(false);
  const ws = useWorkspace(st.api, st.src);

  const set = useCallback((patch: Partial<AppState>) => setSt((s) => ({ ...s, ...patch })), []);
  useEffect(() => writeHash(st), [st]);
  useEffect(() => {
    const on = () => setSt(readHash());
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setModal((m) => (m === "palette" ? null : "palette"));
      } else if (e.key === "Escape") {
        setModal(null);
        setMobileNav(false);
      }
    };
    addEventListener("keydown", key);
    return () => removeEventListener("keydown", key);
  }, []);

  const run = ws.runs.find((r) => r.id === st.run) ?? ws.runs[0];
  const place = run ? run.places[st.place] ?? run.places[0] : undefined;
  const openRun = useCallback(
    (id: string, place = 0, tab: Tab = "Audit") => set({ screen: "run", run: id, place, tab }),
    [set],
  );

  const app: App = useMemo(() => ({ st, set, ws, run, place, modal, setModal, openRun }), [st, set, ws, run, place, modal, openRun]);

  let screen;
  switch (st.screen) {
    case "overview":
      screen = <Overview />;
      break;
    case "runs":
      screen = <Runs />;
      break;
    case "message":
      screen = <Message />;
      break;
    case "readers":
      screen = <Readers />;
      break;
    case "reports":
      screen = <Reports />;
      break;
    case "connect":
      screen = <Connect />;
      break;
    case "settings":
      screen = <Settings />;
      break;
    default:
      screen = <RunScreen />;
  }

  return (
    <AppContext.Provider value={app}>
      <div className="uc">
        <button
          type="button"
          className="uc-mobile-menu"
          aria-label={mobileNav ? "Close navigation" : "Open navigation"}
          aria-expanded={mobileNav}
          onClick={() => setMobileNav((open) => !open)}
        >
          {mobileNav ? "×" : "☰"}
        </button>
        {mobileNav && <button type="button" className="uc-side-backdrop" aria-label="Close navigation" onClick={() => setMobileNav(false)} />}
        <Sidebar mobileOpen={mobileNav} onNavigate={() => setMobileNav(false)} />
        <main className="uc-main">{screen}</main>
        {modal === "palette" && <Palette />}
        {modal === "import" && <ImportModal />}
        {modal === "new" && <NewCheck />}
      </div>
    </AppContext.Provider>
  );
}
