import { Navbar } from "../components/Navbar";
import { useHashState } from "../hooks/useHashState";
import { UmbraNav } from "./UmbraNav";
import { AuditScreen, MaskScreen, MessageScreen, OverviewScreen, ReadersScreen, RunsScreen, TraceScreen } from "./screens";
import "./umbra.css";

const SECTIONS = [
  { id: "overview", label: "Overview" },
  { id: "runs", label: "Runs" },
  { id: "readers", label: "Readers" },
  { id: "secrets", label: "Secrets", off: "0.2" },
  { id: "reports", label: "Reports" },
  { id: "jobs", label: "Jobs", off: "0.2" },
  { id: "settings", label: "Settings", off: "0.2" },
] as const;

const IN_RUN = [
  { id: "trace", label: "Trace" },
  { id: "message", label: "Message" },
  { id: "audit", label: "Channel audit" },
  { id: "mask", label: "Mask and report" },
] as const;

const SCREENS = ["overview", "runs", "readers", "reports", "trace", "message", "audit", "mask"] as const;
const RUNS = ["kv_line", "kv_relay"] as const;

/** The dashboard in demo mode: the screens of version 0.1, read-only, on recorded runs. The state is in the hash
 *  (#s=trace&run=kv_relay), so every screen has a link. Sections that need the model are visible and switched off. */
export function Demo() {
  const [screen, setScreen] = useHashState("s", "overview", SCREENS);
  const [run, setRun] = useHashState("run", "kv_line", RUNS);
  const go = (s: string, r?: string) => {
    if (r) setRun(r);
    setScreen(s);
    window.scrollTo({ top: 0 });
  };
  const inRun = IN_RUN.some((x) => x.id === screen);
  return (
    <div className="umbra-page zone-dark" data-dusk="1">
      <Navbar page="umbra" />
      <UmbraNav page="umbra-demo" />
      <div className="u-dash">
        <aside className="u-side" aria-label="Dashboard">
          <p className="u-mode mono">Demo · read-only</p>
          <ul>
            {SECTIONS.map((s) => (
              <li key={s.id}>
                {"off" in s ? (
                  <span className="u-side-off" title={`Available in the local version (${s.off})`}>
                    {s.label} <span className="mono">{s.off}</span>
                  </span>
                ) : (
                  <button
                    className="u-side-btn"
                    aria-current={screen === s.id || (s.id === "runs" && inRun) ? "page" : undefined}
                    onClick={() => go(s.id === "reports" ? "mask" : s.id)}
                  >
                    {s.label}
                  </button>
                )}
              </li>
            ))}
          </ul>
        </aside>
        <main className="u-main">
          {inRun && (
            <nav className="u-tabs" aria-label="Run">
              <span className="u-crumb mono">
                <button className="u-link" onClick={() => go("runs")}>
                  Runs
                </button>{" "}
                / {run}
              </span>
              <div className="u-tab-row">
                {IN_RUN.map((x) => {
                  const off = run === "kv_relay" && (x.id === "message" || x.id === "mask");
                  return (
                    <button
                      key={x.id}
                      className="u-tab"
                      aria-current={screen === x.id ? "page" : undefined}
                      disabled={off}
                      title={off ? "This run's cells are not in the demo: its numbers come from its report" : undefined}
                      onClick={() => go(x.id)}
                    >
                      {x.label}
                    </button>
                  );
                })}
              </div>
            </nav>
          )}
          {screen === "overview" && <OverviewScreen go={go} />}
          {screen === "runs" && <RunsScreen go={go} />}
          {screen === "readers" && <ReadersScreen />}
          {screen === "trace" && <TraceScreen run={run} go={go} />}
          {screen === "message" && <MessageScreen go={go} />}
          {screen === "audit" && <AuditScreen run={run} />}
          {(screen === "mask" || screen === "reports") && <MaskScreen />}
        </main>
      </div>
    </div>
  );
}
