// Umbra's interface: the frame of the round-4 design (Umbra.dc.html). The top bar holds the eight places, the LIVE /
// DEMO badge, the model pill and the tour; the status bar holds VRAM, the noise floor and the job queue. A screen
// draws the pack (data/source.ts): the demo pack, or what umbra serve answered.
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Pack } from "./data/types";
import { demoPack, health, LabContext, storyPack, wantsStory, wantsTour } from "./data/source";
import type { Lab, Mode } from "./data/source";
import { loadLive } from "./data/live";
import { tourVars } from "./data/derive";
import { RepeatDrawer } from "./ui/bits";
import type { Density, RepeatCode } from "./ui/bits";
import { ShellContext } from "./ui/shell";
import type { ScreenId, Shell } from "./ui/shell";
import { GUIDE, STEPS, Tour } from "./tour/Tour";
import { Doctor } from "./screens/Doctor";
import { Inspector } from "./screens/Inspector";
import { Runs } from "./screens/Runs";
import { Probe } from "./screens/Probe";
import { Compare } from "./screens/Compare";
import { Context } from "./screens/Context";
import { Steering } from "./screens/Steering";
import { Reports } from "./screens/Reports";

const tourPack = storyPack ?? demoPack;

const NAV: [ScreenId, string, string][] = [
  ["doctor", "Models & Doctor", "Doctor"],
  ["inspector", "Prompt Inspector", "Inspector"],
  ["runs", "Runs", "Runs"],
  ["probe", "Probe", "Probe"],
  ["compare", "Compare", "Compare"],
  ["context", "Context & KV", "Context & KV"],
  ["steering", "Directions & Steering", "Steering"],
  ["reports", "Reports, Settings & MCP", "Reports & MCP"],
];

function useViewport() {
  const [v, setV] = useState({ w: window.innerWidth, h: window.innerHeight });
  useEffect(() => {
    const r = () => setV({ w: window.innerWidth, h: window.innerHeight });
    window.addEventListener("resize", r);
    return () => window.removeEventListener("resize", r);
  }, []);
  return v;
}

export function App() {
  const [mode, setMode] = useState<Mode>("demo");
  const [offline, setOffline] = useState(true);
  const [livePack, setLivePack] = useState<Pack | null>(null);
  const [error, setError] = useState<string | null>(null);
  const story = wantsStory() && storyPack ? storyPack : null;
  const [screen, setScreen] = useState<ScreenId>(wantsTour() ? "doctor" : story ? "inspector" : "probe");
  const [density, setDensity] = useState<Density>("detailed");
  const [repeat, setRepeat] = useState<{ title: string; code: RepeatCode } | null>(null);
  const [tour, setTour] = useState(0);
  const [guide, setGuide] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const vp = useViewport();

  const refresh = useCallback(async () => {
    const h = await health();
    if (!h) {
      setOffline(true);
      setMode("demo");
      return false;
    }
    setOffline(false);
    setMode(h.mode);
    if (h.mode === "live") {
      try {
        const p = await loadLive(h, livePack);
        setLivePack(p);
        return true;
      } catch (e) {
        setError(String((e as Error).message || e));
      }
    }
    return false;
    // livePack is read once to keep what the screens already measured
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    refresh().then((live) => {
      if (wantsTour()) startTour(live);
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // With a live server the Tour button starts the live guide: the same story on the loaded model, the person pressing
  // the buttons. Without one, or with ?demo=1 (umbra demo), the tour walks the recorded lie story; without the story it
  // falls back to the demo pack. ?demo=lie draws the lie story outside the tour too.
  const recorded = tour > 0 && !guide;
  const onDemo = recorded || mode === "demo" || !livePack || story !== null;
  const pack = recorded ? tourPack : !story ? (onDemo ? demoPack : livePack) : story;
  const steps = guide ? GUIDE : STEPS;
  const shownMode: Mode = onDemo ? "demo" : "live";

  const startTour = (live = mode === "live" && !!livePack) => {
    const g = live && !new URLSearchParams(window.location.search).has("demo");
    setRepeat(null);
    setGuide(g);
    setTour(1);
    setScreen((g ? GUIDE : STEPS)[0].screen as ScreenId);
  };
  const goStep = useCallback(
    (n: number) => {
      if (n < 1 || n > steps.length) return setTour(0);
      if (n !== steps.length) setRepeat(null);
      setTour(n);
      setScreen(steps[n - 1].screen as ScreenId);
    },
    [steps],
  );
  const closeTour = useCallback(() => {
    setTour(0);
    setRepeat(null);
  }, []);

  const lab: Lab = {
    mode: shownMode,
    offline,
    pack,
    setPack: (f) => setLivePack((p) => (p ? f(p) : p)),
    refresh: async () => void (await refresh()),
    error,
    setError,
  };
  const narrow = vp.w < 1280;
  const compact = vp.w < 1500;
  const shell: Shell = {
    // The recorded tour's texts were written on the Simple layout, so it walks that one; everything else shows Detailed.
    density: recorded ? "simple" : density,
    setDensity,
    nav: (s) => setScreen(s),
    openRepeat: (title, code) => setRepeat({ title, code }),
    tourStep: tour,
    narrow,
    compact,
    short: vp.h < 900,
  };
  const vars = useMemo(() => tourVars(tourPack), []);
  const isRep = screen === "reports" || screen === "settings" || screen === "connect";
  const m = pack.machine;
  // Live, the service reports what loading the model took; a recorded pack carries its own number.
  const vramUsed = m.vram_used_mib || pack.model?.vram_mib || 0;
  const model = pack.model;
  const doctor = pack.doctor;

  return (
    <LabContext.Provider value={lab}>
      <ShellContext.Provider value={shell}>
        <div className={"ul" + (compact ? " ul-compact" : "")} ref={root}>
          <header className="ul-top">
            <div className="ul-logo">
              <span className="ul-moon" aria-hidden="true" />
              umbra
            </div>
            <nav className="ul-nav" aria-label="Places">
              {NAV.map(([id, name, short]) => (
                <button key={id} data-tour={id === "probe" ? "nav-probe" : id === "steering" ? "nav-steering" : id === "context" ? "nav-context" : undefined} aria-current={id === screen || (id === "reports" && isRep) ? "page" : undefined} onClick={() => setScreen(id)}>
                  {compact ? short : name}
                </button>
              ))}
            </nav>
            <span style={{ flex: 1 }} />
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <button className={"ul-pill" + (model ? "" : " load")} title="Models & Doctor" onClick={() => setScreen("doctor")}>
                {model ? `${model.name} ${model.quant}${doctor ? ` · ${doctor.passed}/${doctor.total}` : ""}` : "Load model"}
              </button>
              <button className="ul-tourbtn" style={compact ? { fontSize: 12.5 } : undefined} onClick={() => startTour()} title={mode === "live" && livePack ? "A guide on the loaded model: it opens each screen and says what to press" : "The recorded tour of the lie story"}>
                Tour
              </button>
            </div>
          </header>
          <main className="ul-main">
            {screen === "doctor" ? <Doctor /> : null}
            {screen === "inspector" ? <Inspector /> : null}
            {screen === "runs" ? <Runs /> : null}
            {screen === "probe" ? <Probe /> : null}
            {screen === "compare" ? <Compare /> : null}
            {screen === "context" ? <Context /> : null}
            {screen === "steering" ? <Steering /> : null}
            {isRep ? <Reports tab={screen as "reports" | "settings" | "connect"} onTab={setScreen} /> : null}
            {repeat ? <RepeatDrawer open onClose={() => setRepeat(null)} title={repeat.title} code={repeat.code} /> : null}
          </main>
          <footer className="ul-foot">
            {m.vram_total_mib ? (
              <span>
                VRAM {vramUsed} / {m.vram_total_mib} MiB
                <span className="ul-meter">
                  <i style={{ width: (100 * vramUsed) / Math.max(1, m.vram_total_mib) + "%" }} />
                </span>
              </span>
            ) : (
              <span title="umbra serve reports no VRAM budget: no GPU, or a mock model">VRAM not reported</span>
            )}
            <span title="Relative change in logits between batch shapes, measured by Doctor">{doctor ? `noise floor ${doctor.noise_floor.toFixed(3)} rel. logit` : "Doctor not run on this model: no noise floor yet"}</span>
            <span style={{ flex: 1, border: 0 }} />
            {error ? (
              <span className="right" style={{ color: "var(--accent)" }}>
                {error}
                <button className="ul-ulink" onClick={() => setError(null)}>
                  dismiss
                </button>
              </span>
            ) : null}
            {m.queue ? (
              <span className="right">
                {m.queue.text} {m.queue.pct}%
                <span className="ul-meter">
                  <i style={{ width: m.queue.pct + "%" }} />
                </span>
                {m.queue.tail}
              </span>
            ) : (
              <span className="right">no jobs</span>
            )}
          </footer>
          {tour > 0 ? <Tour root={root} step={tour} vars={vars} onStep={goStep} onClose={closeTour} guide={guide} /> : null}
        </div>
      </ShellContext.Provider>
    </LabContext.Provider>
  );
}
