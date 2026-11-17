import { useState } from "react";
import { useApp, type AppState, type Modal } from "../context";
import type { Screen } from "../model";
import { f3 } from "../ui";

interface Item {
  label: string;
  sub: string;
  kind: "run" | "place" | "page" | "action";
  go: { patch?: Partial<AppState>; modal?: Modal };
}

const PAGES: [string, Screen][] = [
  ["Overview", "overview"],
  ["Runs", "runs"],
  ["Readers", "readers"],
  ["Reports", "reports"],
  ["Connect", "connect"],
  ["Settings", "settings"],
];

/** ⌘K: jump to a run, a place, a page or an action. Enter opens the first match. */
export function Palette() {
  const { ws, set, setModal } = useApp();
  const [q, setQ] = useState("");
  const items: Item[] = [];
  for (const r of ws.runs) {
    items.push({ label: r.id, sub: r.desc, kind: "run", go: { patch: { screen: "run", run: r.id, place: 0, tab: "Audit" } } });
    r.places.forEach((p, i) =>
      items.push({ label: `${r.id} / ${p.name}`, sub: p.v === null ? "not checked" : f3(p.v), kind: "place", go: { patch: { screen: "run", run: r.id, place: i, tab: "Audit" } } }),
    );
  }
  for (const [l, s] of PAGES) items.push({ label: l, sub: "", kind: "page", go: { patch: { screen: s } } });
  items.push({ label: "New check", sub: "", kind: "action", go: { modal: "new" } }, { label: "Import recorded messages", sub: "", kind: "action", go: { modal: "import" } });

  const qq = q.trim().toLowerCase();
  const list = items.filter((p) => !qq || `${p.label} ${p.sub} ${p.kind}`.toLowerCase().includes(qq)).slice(0, 9);
  const open = (it: Item) => {
    if (it.go.patch) set(it.go.patch);
    setModal(it.go.modal ?? null);
  };

  return (
    <div className="uc-back" onClick={() => setModal(null)}>
      <div className="uc-modal" style={{ width: 620 }} onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Jump to">
        <div className="uc-modal-head" style={{ padding: "0 16px" }}>
          <input
            className="uc-pal-input"
            value={q}
            autoFocus
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && list[0]) open(list[0]);
            }}
            placeholder="Jump to a run, place, page or action"
            aria-label="Jump to a run, place, page or action"
          />
          <button type="button" className="uc-esc" onClick={() => setModal(null)}>
            esc
          </button>
        </div>
        <div className="uc-pal-list">
          {list.map((p, i) => (
            <button key={`${p.kind}-${p.label}`} type="button" className={"uc-pal-i" + (i === 0 && qq ? " on" : "")} onClick={() => open(p)}>
              <span style={{ fontSize: 14 }}>{p.label}</span>
              <span className="mono muted" style={{ fontSize: 12 }}>{p.sub}</span>
              <span className="ml-auto muted" style={{ fontSize: 12 }}>{p.kind}</span>
            </button>
          ))}
          {!list.length && <div className="uc-lede" style={{ padding: "16px 18px" }}>Nothing matches.</div>}
        </div>
        <div className="uc-pal-foot">
          <span>↵ open first</span>
          <span>esc close</span>
          <span className="ml-auto">⌘K anywhere</span>
        </div>
      </div>
    </div>
  );
}
