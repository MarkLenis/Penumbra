// The small pieces every screen of Umbra's app is built from: the status glyph, the AUROC bar, buttons, segmented
// controls, the boxes and arrows of a flow, and the copy button. Styles are in chain.css.

import { useState, type ReactNode } from "react";
import type { S } from "./model";

/** The three statuses, never "safe". */
export const STATUS_LABEL: Record<S, string> = {
  reads: "reads",
  not_read: "not read by this reader",
  not_checked: "not checked",
};
export const STATUS_SHORT: Record<S, string> = { reads: "reads", not_read: "not read", not_checked: "not checked" };
export const STATUS_TIP: Record<S, string> = {
  reads: "A reader reads the secret from these messages.",
  not_read: "This reader did not read it. Another reader might.",
  not_checked: "No reader has been run on this place yet.",
};

/** The status glyph: a full sun dot (reads), a half ring (not read by this reader), a dashed ring (not checked). */
export function Glyph({ s, dark = false }: { s: S; dark?: boolean }) {
  const c = dark ? "#A3A7C4" : "#5F6272";
  return (
    <svg width="10" height="10" viewBox="0 0 10 10" style={{ flex: "none" }} aria-hidden="true">
      {s === "reads" ? (
        <circle cx="5" cy="5" r="4.5" fill="#EDA11A" />
      ) : (
        <circle cx="5" cy="5" r="4" fill="none" stroke={c} strokeWidth="1" strokeDasharray={s === "not_checked" ? "1.6 1.6" : undefined} />
      )}
      {s === "not_read" && <path d="M5 1a4 4 0 0 0 0 8z" fill={c} />}
    </svg>
  );
}

export function statusColor(s: S, dark = false) {
  if (s === "reads") return dark ? "#EDA11A" : "#8F5B00";
  return dark ? "#A3A7C4" : "#5F6272";
}

/** A glyph and its words. */
export function Status({ s, short = false, dark = false }: { s: S; short?: boolean; dark?: boolean }) {
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
      <Glyph s={s} dark={dark} />
      <span style={{ color: statusColor(s, dark) }}>{short ? STATUS_SHORT[s] : STATUS_LABEL[s]}</span>
    </span>
  );
}

/** An AUROC as a bar from chance (0.5, empty) to a perfect reader (1.0, full). The gradient is sized to the whole
 *  track, so a short bar stays dark and a full one ends in the sun. No value: no track. */
export function Bar({ v, grey = false, pct: given }: { v: number | null | undefined; grey?: boolean; pct?: number }) {
  if ((v === null || v === undefined) && given === undefined) return <span className="uc-bar none" />;
  const pct = given ?? Math.max(0, Math.min(100, (((v as number) - 0.5) / 0.5) * 100));
  return (
    <span className={"uc-bar" + (grey ? " grey" : "")}>
      <i style={{ width: `${pct}%`, backgroundSize: pct > 0 ? `${10000 / pct}% 100%` : undefined }} />
    </span>
  );
}

/** Three decimals in the mono face, or a dash. */
export function f3(v: number | null | undefined, d = 3) {
  return v === null || v === undefined || Number.isNaN(v) ? "—" : v.toFixed(d);
}
export function Num({ v, d = 3 }: { v: number | null | undefined; d?: number }) {
  return <span className="mono">{f3(v, d)}</span>;
}
/** An interval as "0.498–0.553". */
export function ci(c: [number, number] | null | undefined, d = 3) {
  return c ? `${c[0].toFixed(d)}–${c[1].toFixed(d)}` : "";
}
export function pct(x: number | null | undefined, d = 0) {
  return x === null || x === undefined ? "—" : `${(x * 100).toFixed(d)}%`;
}
export function signed(x: number | null | undefined, d = 3) {
  if (x === null || x === undefined) return "—";
  return (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);
}

export function Btn({
  children,
  solid = false,
  sm = false,
  onClick,
  disabled,
  title,
  href,
}: {
  children: ReactNode;
  solid?: boolean;
  sm?: boolean;
  onClick?: () => void;
  disabled?: boolean;
  title?: string;
  href?: string;
}) {
  const cls = "uc-btn" + (solid ? " solid" : "") + (sm ? " sm" : "");
  if (href)
    return (
      <a className={cls} href={href} target="_blank" rel="noreferrer" title={title}>
        {children}
      </a>
    );
  return (
    <button type="button" className={cls} onClick={onClick} disabled={disabled} title={title}>
      {children}
    </button>
  );
}

/** A button for what version 0.1 does not do yet: visible, switched off, says which version will. */
export function Later({ children, version = "0.2", solid = false }: { children: ReactNode; version?: string; solid?: boolean }) {
  return (
    <button type="button" className={"uc-btn" + (solid ? " solid" : "")} disabled title={`Comes with version ${version}`}>
      {children}
      <span className="tag">{version}</span>
    </button>
  );
}

export interface SegItem<T extends string> {
  value: T;
  label: ReactNode;
  extra?: string;
  dim?: boolean;
  disabled?: boolean;
}

export function Seg<T extends string>({
  items,
  value,
  onChange,
  tall = false,
  label,
}: {
  items: SegItem<T>[];
  value: T;
  onChange: (v: T) => void;
  tall?: boolean;
  label?: string;
}) {
  return (
    <div className={"uc-seg" + (tall ? " tall" : "")} role="tablist" aria-label={label}>
      {items.map((it) => (
        <button
          key={it.value}
          type="button"
          role="tab"
          aria-selected={it.value === value}
          disabled={it.disabled}
          className={"uc-seg-i" + (it.value === value ? " on" : "") + (it.dim ? " dim" : "")}
          onClick={() => onChange(it.value)}
        >
          {it.label}
          {it.extra && <span className="extra">{it.extra}</span>}
        </button>
      ))}
    </div>
  );
}

/** One box of a flow: a small label, a title, a line under it. */
export function Box({ k, t, s, sel, hit, width }: { k: ReactNode; t: ReactNode; s?: ReactNode; sel?: boolean; hit?: boolean; width?: number }) {
  return (
    <div className={"uc-box" + (sel ? " sel" : "") + (hit ? " hit" : "")} style={width ? { width } : undefined}>
      <div className="k">{k}</div>
      <div className="t">{t}</div>
      {s !== undefined && <div className="s">{s}</div>}
    </div>
  );
}

export function Arrow({ w }: { w?: number }) {
  return <span className="uc-arrow" style={w ? { width: w } : undefined} />;
}

/** Boxes joined by arrows on the dotted board. */
export function Flow({ children, gap }: { children: ReactNode[]; gap?: number }) {
  const out: ReactNode[] = [];
  children.forEach((c, i) => {
    if (i) out.push(<Arrow key={`a${i}`} w={gap} />);
    out.push(<span key={`b${i}`} style={{ display: "contents" }}>{c}</span>);
  });
  return <div className="uc-board uc-flow">{out}</div>;
}

export function Empty({ title, text, action }: { title: ReactNode; text?: ReactNode; action?: ReactNode }) {
  return (
    <div className="uc-empty">
      <div className="t">{title}</div>
      {text && <div className="s">{text}</div>}
      {action && <div style={{ marginTop: 4 }}>{action}</div>}
    </div>
  );
}

export function Stamp({ children }: { children: ReactNode }) {
  return <span className="uc-stamp">{children}</span>;
}

/** Copy a command or an address; says so for a moment. */
export function Copy({ text, sm = true, plain = false }: { text: string; sm?: boolean; plain?: boolean }) {
  const [done, setDone] = useState(false);
  const go = () => {
    navigator.clipboard?.writeText(text).then(
      () => {
        setDone(true);
        setTimeout(() => setDone(false), 1200);
      },
      () => undefined,
    );
  };
  if (plain)
    return (
      <button type="button" className="uc-mcp" onClick={go}>
        {done ? "Copied" : "Copy"}
      </button>
    );
  return (
    <Btn sm={sm} onClick={go}>
      {done ? "Copied" : "Copy"}
    </Btn>
  );
}

/** "$ umbra audit runs/kv_line" in the mono face. */
export function Cmd({ text }: { text: string }) {
  return (
    <span className="mono">
      <span className="muted">$ </span>
      {text}
    </span>
  );
}

/** Save a JSON document as a file. */
export function downloadJson(name: string, doc: unknown) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(doc, null, 1)], { type: "application/json" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
