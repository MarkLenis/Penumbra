import { useApp } from "./context";
import type { Screen } from "./model";
import { Glyph, STATUS_SHORT, STATUS_TIP, statusColor, f3 } from "./ui";

const host = (base: string) => base.replace(/^https?:\/\//, "").replace(/\/$/, "");

/** The dark sidebar: pages, the runs of the workspace with their places, the legend of statuses, the service. */
export function Sidebar({ mobileOpen, onNavigate }: { mobileOpen: boolean; onNavigate: () => void }) {
  const { st, set, ws, run: current, setModal, openRun } = useApp();
  const inRun = st.screen === "run" || st.screen === "message";
  const item = (label: string, screen: Screen) => (
    <button key={screen} type="button" className={"uc-nav-i" + (st.screen === screen ? " on" : "")} onClick={() => set({ screen })}>
      {label}
    </button>
  );
  return (
    <aside className={"uc-side" + (mobileOpen ? " mobile-open" : "")} aria-label="Umbra" onClick={onNavigate}>
      <div className="uc-brand">
        <span className="uc-brand-ring" aria-hidden="true" />
        <span className="uc-brand-name">umbra</span>
        <button type="button" className="uc-kbd" onClick={() => setModal("palette")} title="Jump to a run, place, page or action">
          ⌘K
        </button>
      </div>
      <nav className="uc-nav">
        {item("Overview", "overview")}
        <button
          type="button"
          className={"uc-nav-i" + (st.screen === "runs" ? " on" : inRun ? " lit" : "")}
          onClick={() => set({ screen: "runs" })}
        >
          Runs
        </button>
        <div className="uc-nav-runs">
          {ws.runs.map((r) => {
            const open = inRun && current?.id === r.id;
            return (
              <div key={r.id}>
                <button
                  type="button"
                  className={"uc-nav-i uc-nav-run" + (open ? " lit" : "")}
                  onClick={() => openRun(r.id, 0, "Audit")}
                  aria-expanded={open}
                  title={r.id}
                >
                  <span className="caret">{open ? "▾" : "▸"}</span>
                  <span className="mono">{r.id}</span>
                </button>
                {open && (
                  <div className="uc-nav-places">
                    {r.places.map((p, i) => (
                      <button
                        key={p.id}
                        type="button"
                        className={"uc-nav-i uc-nav-place" + (i === st.place ? " on" : "")}
                        onClick={() => set({ screen: "run", place: i })}
                      >
                        <Glyph s={p.s} dark />
                        <span className="name">{p.name}</span>
                        <span className="nowrap" style={{ color: statusColor(p.s, true) }}>
                          {STATUS_SHORT[p.s]}
                        </span>
                        {p.v !== null && <span className="mono">{f3(p.v)}</span>}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
        {item("Readers", "readers")}
        {item("Reports", "reports")}
        {item("Connect", "connect")}
        {item("Settings", "settings")}
      </nav>
      <div className="uc-legend">
        <div style={{ marginBottom: 4 }}>Statuses</div>
        {(["reads", "not_read", "not_checked"] as const).map((s) => (
          <div key={s} className="uc-legend-i" data-tip={STATUS_TIP[s]} style={{ color: statusColor(s, true) }}>
            <Glyph s={s} dark />
            {s === "not_read" ? "not read by this reader" : STATUS_SHORT[s]}
          </div>
        ))}
        <div className="uc-legend-safe">There is no "safe".</div>
      </div>
      <button
        type="button"
        className="uc-conn"
        onClick={() => set({ screen: "settings" })}
        title={ws.conn === "up" ? `umbra serve ${ws.version ?? ""} answers` : "umbra serve does not answer: recorded runs"}
      >
        <span className={"uc-conn-dot" + (ws.conn === "up" ? "" : " off")} />
        {ws.source === "live" ? host(ws.base) : ws.conn === "checking" ? "checking…" : "recorded runs"}
      </button>
    </aside>
  );
}
