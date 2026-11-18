import type { CSSProperties, ReactNode } from "react";
import { content, parts } from "../content";
import type { Role, SourceFile } from "../types";
import { RoleMark } from "./Puppet";

/** How far a number can be trusted: result, pilot, demo or illustration. Shown next to every figure. */
export function Stamp({ kind, children }: { kind: keyof typeof content.stamps; children?: ReactNode }) {
  return (
    <span className="stamp" data-kind={kind}>
      {children ?? content.stamps[kind]}
    </span>
  );
}

/** The logs and batches a figure was built from. */
export function Source({ files, batches, children }: { files?: SourceFile[]; batches?: string[]; children?: ReactNode }) {
  return (
    <details className="source">
      <summary>{content.common.source}</summary>
      {children}
      <ul>
        {files?.map((f) => (
          <li key={f.path}>
            <code>{f.path}</code>
          </li>
        ))}
        {batches?.map((b) => (
          <li key={b}>
            <code>{b}</code>
          </li>
        ))}
      </ul>
    </details>
  );
}

/** A role named in text: its shape, its colour and its word. */
export function RoleName({ role, children }: { role: Role; children?: ReactNode }) {
  return (
    <span className={`role role-${role}`}>
      <RoleMark role={role} />
      {children ?? content.roles[role]}
    </span>
  );
}

/** A content string with {slots} filled by nodes: <Rich text="one {mafioso}" slots={{ mafioso: <RoleName .../> }} /> */
export function Rich({ text, slots }: { text: string; slots: Record<string, ReactNode> }) {
  return (
    <>
      {parts(text).map((p, i) => (
        <span key={i}>{p.slot ? (slots[p.slot] ?? `{${p.slot}}`) : p.text}</span>
      ))}
    </>
  );
}

interface SegmentedProps<T extends string> {
  legend: string;
  name: string;
  value: T;
  options: readonly { value: T; label: string }[];
  onChange: (value: T) => void;
  /** the name the guide points at it by (data-target) */
  target?: string;
}

/** A radio group drawn as hard tabs: arrow keys, focus and screen readers come from the native inputs. */
export function Segmented<T extends string>({ legend, name, value, options, onChange, target }: SegmentedProps<T>) {
  return (
    <fieldset className="segmented" data-target={target}>
      <legend>{legend}</legend>
      <div className="opts" style={{ "--seg-cols": options.length % 3 === 0 ? 3 : options.length <= 3 ? options.length : 2 } as CSSProperties}>
        {options.map((o) => (
          <label key={o.value}>
            <input type="radio" name={name} value={o.value} checked={o.value === value} onChange={() => onChange(o.value)} />
            {o.label}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

export function FigureState({ error }: { error: string | null }) {
  return <p className="mono">{error ? content.common.failed : content.common.loading}</p>;
}
