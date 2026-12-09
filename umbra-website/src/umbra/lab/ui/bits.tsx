// Small pieces every screen uses: status chips, the Simple / Detailed switch, the selector line, How to repeat
// (panel and drawer), warnings. Shapes and words follow the designer's Status, RepeatPanel and RepeatDrawer.
import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import type { Status as St, Warning } from "../data/types";

export type ChipKind = St | "above" | "below";
const CHIP_TEXT: Record<ChipKind, string> = {
  reads: "reads",
  not_read: "not read by this reader",
  not_checked: "not checked",
  above: "above noise floor",
  below: "below noise floor",
};

export function Status({ k, sm, label }: { k: ChipKind; sm?: boolean; label?: string }) {
  const text = label ?? (sm && k === "not_read" ? "not read" : CHIP_TEXT[k]);
  return (
    <span className={`ul-st ${k}${sm ? " sm" : ""}`}>
      <i aria-hidden="true" />
      {text}
    </span>
  );
}

/** A term with a dotted underline that explains itself on hover or keyboard focus. The tip is fixed to the viewport,
    so panels with overflow: hidden do not clip it. */
export function Term({ tip, children }: { tip: ReactNode; children: ReactNode }) {
  const [at, setAt] = useState<{ x: number; y: number; up: boolean } | null>(null);
  const show = (el: HTMLElement) => {
    const r = el.getBoundingClientRect();
    const up = r.bottom + 160 > window.innerHeight;
    setAt({ x: Math.max(8, Math.min(r.left, window.innerWidth - 348)), y: up ? r.top - 8 : r.bottom + 8, up });
  };
  return (
    <span className="ul-term" tabIndex={0} onMouseEnter={(e) => show(e.currentTarget)} onMouseLeave={() => setAt(null)} onFocus={(e) => show(e.currentTarget)} onBlur={() => setAt(null)}>
      {children}
      {at ? (
        <span role="tooltip" className="ul-tip" style={{ left: at.x, top: at.y, transform: at.up ? "translateY(-100%)" : undefined }}>
          {tip}
        </span>
      ) : null}
    </span>
  );
}

export type Density = "simple" | "detailed";

export function DensitySwitch({ value, onChange }: { value: Density; onChange: (d: Density) => void }) {
  return (
    <div className="ul-seg" role="group" aria-label="Detail">
      {(["simple", "detailed"] as Density[]).map((d) => (
        <button key={d} aria-pressed={value === d} onClick={() => onChange(d)}>
          {d === "simple" ? "Simple" : "Detailed"}
        </button>
      ))}
    </div>
  );
}

export function Seg<T extends string | number>({
  items,
  value,
  onChange,
  light,
  mono,
  label,
}: {
  items: [T, string][];
  value: T;
  onChange: (v: T) => void;
  light?: boolean;
  mono?: boolean;
  label?: string;
}) {
  return (
    <div className={`ul-seg${light ? " light" : ""}`} role="group" aria-label={label} style={mono ? { font: "500 13px/1 var(--mono)", fontStretch: "87.5%" } : undefined}>
      {items.map(([v, name]) => (
        <button key={String(v)} aria-pressed={v === value} onClick={() => onChange(v)}>
          {name}
        </button>
      ))}
    </div>
  );
}

export function RepeatButton({ onClick, tour, sm }: { onClick: () => void; tour?: string; sm?: boolean }) {
  return (
    <button className={`ul-btn${sm ? " sm" : ""}`} data-tour={tour} onClick={onClick}>
      <code>&lt;/&gt;</code>Repeat
    </button>
  );
}

export function Dot() {
  return <span className="ul-dot">·</span>;
}

/** One "Run x ▾" item of the selector line; with items it opens a menu. */
export function Selector({
  name,
  value,
  onClick,
  children,
  open,
  onClose,
  tour,
}: {
  name: string;
  value: string;
  tour?: string;
  onClick?: () => void;
  children?: ReactNode;
  open?: boolean;
  onClose?: () => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const off = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) onClose?.();
    };
    const esc = (e: KeyboardEvent) => e.key === "Escape" && onClose?.();
    document.addEventListener("mousedown", off);
    window.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("mousedown", off);
      window.removeEventListener("keydown", esc);
    };
  }, [open, onClose]);
  return (
    <div className="ul-sel" ref={ref} data-tour={tour}>
      {name}
      {onClick ? (
        <button onClick={onClick} aria-expanded={children ? !!open : undefined}>
          {value} ▾
        </button>
      ) : (
        <b>{value}</b>
      )}
      {open && children ? <div className="ul-menu">{children}</div> : null}
    </div>
  );
}

export function Warn({ w }: { w: Warning }) {
  return (
    <div className="ul-warn">
      <span className="ul-tri" aria-hidden="true" />
      <span>
        <b style={{ fontWeight: 600 }}>{w.head}</b> {w.text}
      </span>
    </div>
  );
}

export interface RepeatCode {
  cli: string;
  py: string;
  mcp: string;
  json?: string;
}

function useCopy(): [boolean, (text: string) => void] {
  const [copied, setCopied] = useState(false);
  const t = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(t.current), []);
  return [
    copied,
    (text: string) => {
      navigator.clipboard?.writeText(text).catch(() => undefined);
      setCopied(true);
      window.clearTimeout(t.current);
      t.current = window.setTimeout(() => setCopied(false), 1200);
    },
  ];
}

const wrapCli = (cli: string) => "$ " + cli.replace(/ --/g, " \\\n    --").replace(/ && /g, " && \\\n");

/** "How to repeat" beside the main table of a measurement screen. */
export function RepeatPanel({ code, warns, okText }: { code: RepeatCode; warns: Warning[]; okText?: string }) {
  const [tab, setTab] = useState<"cli" | "py" | "mcp">("cli");
  const [copied, copy] = useCopy();
  const raw = code[tab];
  const note = { cli: "Same arguments as this screen.", py: "pip install umbralab", mcp: "Once umbra mcp is connected." }[tab];
  return (
    <section className="ul-panel" style={{ gap: 16, height: "100%", padding: "24px 28px 28px" }}>
      <div style={{ display: "flex", alignItems: "baseline", gap: 12, flexWrap: "wrap" }}>
        <span style={{ fontSize: 17, fontWeight: 600 }}>How to repeat</span>
        <span style={{ flex: 1 }} />
        <div className="ul-utabs" role="tablist">
          {(
            [
              ["cli", "CLI"],
              ["py", "Python"],
              ["mcp", "MCP"],
            ] as const
          ).map(([id, name]) => (
            <button key={id} role="tab" aria-selected={tab === id} onClick={() => setTab(id)}>
              {name}
            </button>
          ))}
        </div>
      </div>
      <pre className="ul-code">{tab === "cli" ? wrapCli(raw) : raw}</pre>
      <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
        <button className="ul-btn md" onClick={() => copy(raw)}>
          {copied ? "Copied" : "Copy command"}
        </button>
        <span style={{ fontSize: 12.5, color: "var(--ink-3)" }}>{note}</span>
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 8, paddingTop: 16, borderTop: "1px solid var(--hair)" }}>
        <span style={{ fontSize: 14, fontWeight: 600 }}>Warnings</span>
        {warns.length ? warns.map((w, i) => <Warn key={i} w={w} />) : <span style={{ fontSize: 13, color: "var(--ink-2)" }}>{okText ?? "None for this run."}</span>}
      </div>
    </section>
  );
}

/** The drawer behind every Repeat button: CLI, Python, MCP (and JSON in Detailed). */
export function RepeatDrawer({ open, onClose, title, code }: { open: boolean; onClose: () => void; title: string; code: RepeatCode }) {
  const [tab, setTab] = useState<"cli" | "py" | "mcp" | "json">("cli");
  const [copied, copy] = useCopy();
  useEffect(() => {
    if (!open) return;
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [open, onClose]);
  if (!open) return null;
  const ids: ["cli" | "py" | "mcp" | "json", string][] = [
    ["cli", "CLI"],
    ["py", "Python"],
    ["mcp", "MCP"],
  ];
  if (code.json) ids.push(["json", "JSON"]);
  const t = ids.some((x) => x[0] === tab) ? tab : "cli";
  const raw = t === "json" ? code.json ?? "" : code[t];
  const notes = {
    cli: "Same arguments as this screen. Runs against the same runs/ folder.",
    py: "pip install umbralab · the Python API behind the screen.",
    mcp: "Tool call for Claude Code or Cursor once umbra mcp is connected (Reports, Settings & MCP → Connect).",
    json: "The result this screen is drawn from.",
  };
  return (
    <>
      <div className="ul-scrim" onClick={onClose} />
      <aside className="ul-drawer" data-tour="repeat-block" role="dialog" aria-label={"How to repeat: " + title}>
        <div style={{ display: "flex", alignItems: "center", gap: 12, height: 48, padding: "0 10px 0 18px", flex: "none", borderBottom: "1px solid var(--hair)" }}>
          <span style={{ fontSize: 15, fontWeight: 600 }}>How to repeat</span>
          <span style={{ fontSize: 13, color: "var(--ink-3)" }}>{title}</span>
          <span style={{ flex: 1 }} />
          <button className="ul-x" onClick={onClose} aria-label="Close">
            ×
          </button>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 16, height: 42, padding: "0 18px", flex: "none" }}>
          <div className="ul-utabs" role="tablist">
            {ids.map(([id, name]) => (
              <button key={id} role="tab" aria-selected={t === id} onClick={() => setTab(id)}>
                {name}
              </button>
            ))}
          </div>
          <span style={{ flex: 1 }} />
          <button className="ul-ulink" onClick={() => copy(raw)}>
            {copied ? "Copied" : "Copy"}
          </button>
        </div>
        <div style={{ flex: 1, minHeight: 0, overflow: "auto", padding: "0 14px 14px" }}>
          <pre className="ul-code">{t === "cli" ? "$ " + raw : raw}</pre>
          <div style={{ marginTop: 10, fontSize: 12.5, color: "var(--ink-3)" }}>{notes[t]}</div>
          {t === "cli" ? (
            <div className="ul-demo-note" style={{ marginTop: 16 }}>
              Done with the tour? Load your own GGUF in Models &amp; Doctor, or import an .npz in Runs.
            </div>
          ) : null}
        </div>
      </aside>
    </>
  );
}

/** The page frame: title, question, the selector line and the actions on the right. */
/** A screen: title, selector bar, content. `question` is no longer drawn (9 December 2026: the subtitles were removed);
    the screens keep it as the one-line statement of what they answer. */
export function Page({ title, bar, children }: { title: string; question?: string; bar?: ReactNode; children: ReactNode }) {
  return (
    <div className="ul-page">
      <div className="ul-page-in">
        <header className="ul-head">
          <h1>{title}</h1>
          {bar ? <div className="ul-bar">{bar}</div> : null}
        </header>
        {children}
      </div>
    </div>
  );
}

export const f2 = (x: number) => x.toFixed(2);
export const f3 = (x: number) => x.toFixed(3);
export const signed = (x: number, d = 2) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);
export const pct = (x: number) => (x * 100).toFixed(2) + "%";
export const Lname = (l: number) => "L" + l;
