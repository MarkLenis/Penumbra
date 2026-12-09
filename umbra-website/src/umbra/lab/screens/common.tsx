// The parts of a screen's header line every measurement screen shares: the selectors on the left, then the last
// run, Repeat and the primary action on the right.
import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import { useLab } from "../data/source";
import { RepeatButton } from "../ui/bits";
import type { RepeatCode } from "../ui/bits";
import { useShell } from "../ui/shell";

export function Bar({
  sels,
  meta,
  action,
  onAction,
  busy,
  repeat,
  extra,
}: {
  sels: ReactNode;
  meta?: string;
  action?: string;
  onAction?: () => Promise<void> | void;
  busy?: boolean;
  repeat?: { title: string; code: RepeatCode; tour?: string };
  /** Kept so callers compile; the Simple / Detailed switch is no longer shown. */
  density?: boolean;
  extra?: ReactNode;
}) {
  const sh = useShell();
  const act = useAction();
  const secs = useElapsed(!!busy);
  return (
    <>
      <div className="ul-sels">{sels}</div>
      <div className="ul-acts">
        {meta ? <span className="ul-meta">{meta}</span> : null}
        {extra}
        {repeat ? <RepeatButton tour={repeat.tour} onClick={() => sh.openRepeat(repeat.title, repeat.code)} /> : null}
        {action ? (
          <button className="ul-btn-p" data-tour="page-action" disabled={busy} onClick={() => act(onAction)}>
            {busy ? `Running… ${secs} s` : action}
          </button>
        ) : null}
      </div>
    </>
  );
}

/** Runs an action on a live server; in the demo it says why nothing is computed. */
export function useAction() {
  const lab = useLab();
  return async (f?: () => Promise<void> | void) => {
    if (lab.mode === "demo") {
      lab.setError(lab.offline ? "Demo: these numbers are recorded. Run umbra serve to measure your own model." : "Demo mode: nothing is computed. Restart umbra serve without --demo to measure.");
      return;
    }
    try {
      await f?.();
      // a later action that worked makes an earlier error stale
      lab.setError(null);
    } catch (e) {
      lab.setError(String((e as Error).message || e));
    }
  };
}

/** Whole seconds since `on` turned true, so a long run shows that it is still going. */
export function useElapsed(on: boolean): number {
  const [secs, setSecs] = useState(0);
  useEffect(() => {
    if (!on) return;
    setSecs(0);
    const t0 = Date.now();
    const id = setInterval(() => setSecs(Math.floor((Date.now() - t0) / 1000)), 500);
    return () => clearInterval(id);
  }, [on]);
  return secs;
}

export function useBusy(): [boolean, (f: () => Promise<void>) => Promise<void>] {
  const [busy, setBusy] = useState(false);
  return [
    busy,
    async (f) => {
      setBusy(true);
      try {
        await f();
      } finally {
        setBusy(false);
      }
    },
  ];
}

export function Tabs<T extends string>({ items, value, onChange, right }: { items: [T, string][]; value: T; onChange: (v: T) => void; right?: ReactNode }) {
  return (
    <div className="ul-tabs" role="tablist">
      {items.map(([id, name]) => (
        <button key={id} role="tab" aria-selected={id === value} onClick={() => onChange(id)}>
          {name}
        </button>
      ))}
      <span style={{ flex: 1 }} />
      {right}
    </div>
  );
}

export function Empty({ title, text, children }: { title: string; text: string; children?: ReactNode }) {
  return (
    <section className="ul-panel ul-hero" style={{ alignItems: "flex-start", gap: 10 }}>
      <span style={{ fontSize: 20, fontWeight: 500 }}>{title}</span>
      <span className="ul-sub" style={{ maxWidth: "70ch" }}>
        {text}
      </span>
      {children}
    </section>
  );
}

/** A label: value row of the spec lists (Doctor, Runs). */
export function Spec({ k, v, mono = true }: { k: string; v: ReactNode; mono?: boolean }) {
  return (
    <div style={{ display: "grid", gridTemplateColumns: "150px minmax(0,1fr)", gap: 16, padding: "7px 0", borderTop: "1px solid var(--row)", fontSize: 13 }}>
      <span style={{ color: "var(--ink-3)" }}>{k}</span>
      <span style={mono ? { font: "400 12.5px/1.4 var(--mono)", fontStretch: "87.5%", overflowWrap: "anywhere" } : undefined}>{v}</span>
    </div>
  );
}
