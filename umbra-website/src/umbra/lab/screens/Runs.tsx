// Runs: what was captured, from which model, and is it intact? After ScreenRuns of round 4: the runs table (span 8)
// beside the selected run's card (span 4), and the two ways a run is made, Import arrays (no GPU) and Capture from
// GGUF, as modals that build the same command the CLI takes.
import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import type { Run } from "../data/types";
import { post, useLab } from "../data/source";
import { Page, Seg } from "../ui/bits";
import { useShell } from "../ui/shell";
import { Empty, Spec, useAction, useBusy } from "./common";

type Modal = null | "import" | "capture";

const integrity = (r: Run): [string, boolean] => (r.format < 2 ? ["no manifest", false] : r.verified ? ["SHA-256 verified", true] : ["manifest not checked", true]);
const fmtLine = (r: Run) => `Format v${r.format}${r.origin ? " · " + r.origin : ""}`;

export function Runs() {
  const lab = useLab();
  const sh = useShell();
  const { pack } = lab;
  const runs = pack.runs;
  const [pick, setPick] = useState(0);
  const [modal, setModal] = useState<Modal>(null);
  const r = runs[Math.min(pick, runs.length - 1)];
  const m = pack.machine;

  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && setModal(null);
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, []);

  const cols = sh.narrow ? "minmax(150px,1.4fr) 120px 110px 120px" : "minmax(220px,1.4fr) minmax(150px,1fr) minmax(140px,1fr) 160px";
  const where = (
    <span style={{ fontSize: 13, color: "var(--ink-2)" }}>
      {runs.length} run{runs.length === 1 ? "" : "s"} in <span className="ul-mono" style={{ color: "var(--ink)" }}>{m.runs_dir || "runs/"}</span>
      {m.runs_size ? (
        <>
          {" · "}
          <span className="ul-mono" style={{ color: "var(--ink)" }}>
            {m.runs_size}
          </span>
        </>
      ) : null}
    </span>
  );
  const bar = (
    <>
      <div className="ul-sels">{where}</div>
      <div className="ul-acts">
        <button className="ul-btn-o" onClick={() => setModal("import")}>
          Import arrays
        </button>
        <button className={modal ? "ul-btn-o" : "ul-btn-p"} onClick={() => setModal("capture")}>
          Capture from GGUF
        </button>
      </div>
    </>
  );

  return (
    <>
      <Page title="Runs" question="What was captured, from which model, and is it intact?" bar={bar}>
        {!r ? (
          <Empty title="No runs yet" text="A run is a folder of captured activations with their labels. Capture one from a GGUF on this machine, or import arrays you already have from PyTorch, TransformerLens or nnsight." />
        ) : (
          <div className="ul-g12">
            <section className="ul-panel" style={{ gridColumn: sh.narrow ? "span 12" : "span 8", padding: "12px 28px 16px" }}>
              <div className="ul-th" style={{ gridTemplateColumns: cols, height: 40 }}>
                <span>Run</span>
                <span>Model</span>
                <span>Records</span>
                <span>Integrity</span>
              </div>
              {runs.map((x, i) => {
                const [integ, ok] = integrity(x);
                return (
                  <div
                    key={x.id}
                    className={"ul-tr ul-pick" + (x === r ? " on" : "")}
                    style={{ gridTemplateColumns: cols, minHeight: 58, borderTop: i ? "1px solid var(--row)" : undefined }}
                    role="button"
                    tabIndex={0}
                    aria-pressed={x === r}
                    onClick={() => setPick(i)}
                    onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && setPick(i)}
                  >
                    <span style={{ display: "flex", flexDirection: "column", gap: 3, minWidth: 0 }}>
                      <span className="ul-mono" style={{ fontSize: 13.5, fontWeight: 600, overflowWrap: "anywhere" }}>
                        {x.id}
                      </span>
                      <span style={{ fontSize: 12.5, color: "var(--ink-3)" }}>{fmtLine(x)}</span>
                    </span>
                    <span style={{ fontSize: 13 }}>{x.model || "—"}</span>
                    <span style={{ fontSize: 13, color: x.groups == null ? "var(--warn-icon)" : undefined }}>
                      <span className="ul-mono" style={{ fontWeight: 600 }}>
                        {x.records}
                      </span>{" "}
                      {x.groups == null ? "no group column" : `${x.groups} groups`}
                    </span>
                    <span style={{ fontSize: 13, color: ok ? "var(--ink-2)" : "var(--warn-icon)" }}>{integ}</span>
                  </div>
                );
              })}
            </section>
            <RunCard r={r} span={sh.narrow ? 12 : 4} />
          </div>
        )}
      </Page>
      {modal === "import" ? <ImportModal onClose={() => setModal(null)} /> : null}
      {modal === "capture" ? <CaptureModal onClose={() => setModal(null)} /> : null}
    </>
  );
}

function RunCard({ r, span }: { r: Run; span: number }) {
  const sh = useShell();
  const [integ] = integrity(r);
  const label = r.labels[0] ?? "<label>";
  const cmd = `umbra probe runs/${r.id} --label ${label}\numbra probe runs/${r.id} --label ${label} --point ${r.points[0] ?? "resid.last"} --preset thorough`;
  return (
    <section className="ul-panel" style={{ gridColumn: `span ${span}`, padding: "24px 28px 28px", display: "flex", flexDirection: "column", gap: 4 }}>
      <span className="ul-mono" style={{ fontSize: 16, fontWeight: 600, overflowWrap: "anywhere" }}>
        {r.id}
      </span>
      <span style={{ fontSize: 13, color: "var(--ink-3)", marginBottom: 12 }}>{fmtLine(r)}</span>
      <Spec k="Model" v={r.model || "—"} mono={false} />
      <Spec k="Records" v={<span style={{ color: r.groups == null ? "var(--warn-icon)" : undefined }}>{`${r.records} · ${r.groups == null ? "no group column" : r.groups + " groups"}`}</span>} mono={false} />
      <Spec k="Labels" v={r.labels.join(", ") || "—"} />
      <Spec k="Points" v={r.points.join(" · ") || "—"} />
      {r.size ? <Spec k="On disk" v={r.size} /> : null}
      <Spec k="Manifest" v={<span style={{ color: r.format < 2 ? "var(--warn-icon)" : undefined }}>{r.format < 2 ? "no manifest · format v1" : r.sha ? `sha256 ${r.sha} · ${integ === "SHA-256 verified" ? "verified" : "not checked"}` : "format v2 · hash not shown by the server"}</span>} />
      {r.groups == null ? (
        <p style={{ margin: "10px 0 0", fontSize: 13, color: "var(--ink-2)" }}>
          Without a group column every record counts as independent, so the intervals come out narrower than they are. Import the run again with <span className="ul-mono">--group-col</span>.
        </p>
      ) : null}
      <span style={{ fontSize: 14, fontWeight: 600, marginTop: 20 }}>Commands</span>
      <pre className="ul-code" style={{ margin: "8px 0 0", whiteSpace: "pre-wrap" }}>
        {cmd}
      </pre>
      <div style={{ display: "flex", alignItems: "center", gap: 20, marginTop: 16, flexWrap: "wrap" }}>
        <button className="ul-btn-o" onClick={() => sh.nav("probe")}>
          Open in Probe
        </button>
        <button className="ul-ulink" onClick={() => sh.nav("compare")}>
          Compare with another run
        </button>
      </div>
    </section>
  );
}

function ModalFrame({ title, sub, onClose, children, foot }: { title: string; sub: string; onClose: () => void; children: ReactNode; foot: ReactNode }) {
  return (
    <>
      <div className="ul-scrim" onClick={onClose} />
      <div className="ul-modal" role="dialog" aria-modal="true" aria-label={title} style={{ width: "min(720px, calc(100% - 40px))" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10, padding: "18px 20px 14px", borderBottom: "1px solid var(--row)" }}>
          <span style={{ fontSize: 16, fontWeight: 600 }}>{title}</span>
          <span style={{ fontSize: 13, color: "var(--ink-3)" }}>{sub}</span>
          <span style={{ flex: 1 }} />
          <button className="ul-x" aria-label="Close" onClick={onClose}>
            ×
          </button>
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 16, padding: "18px 20px", maxHeight: "calc(100vh - 260px)", overflow: "auto" }}>{children}</div>
        <div style={{ display: "flex", alignItems: "center", gap: 10, padding: "14px 20px 18px", borderTop: "1px solid var(--row)" }}>{foot}</div>
      </div>
    </>
  );
}

function Field({ label, hint, value, onChange, placeholder }: { label: string; hint?: string; value: string; onChange: (v: string) => void; placeholder?: string }) {
  return (
    <label style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 13 }}>
      <span style={{ fontWeight: 600 }}>
        {label} {hint ? <span style={{ fontWeight: 400, color: "var(--ink-3)" }}>· {hint}</span> : null}
      </span>
      <input className="ul-field" value={value} placeholder={placeholder} onChange={(e) => onChange(e.target.value)} />
    </label>
  );
}

const quote = (s: string) => (/^[\w./~:-]+$/.test(s) ? s : JSON.stringify(s));
const stem = (p: string) => (p.split(/[\\/]/).pop() ?? "").replace(/\.[^.]+$/, "").replace(/[^\w-]+/g, "_");

function ImportModal({ onClose }: { onClose: () => void }) {
  const lab = useLab();
  const act = useAction();
  const [busy, during] = useBusy();
  const [arrays, setArrays] = useState("");
  const [labels, setLabels] = useState("");
  const [labelCol, setLabelCol] = useState("label");
  const [groupCol, setGroupCol] = useState("group");
  const [textCol, setTextCol] = useState("text");
  const [point, setPoint] = useState("resid.all");
  const [name, setName] = useState("");
  const [overwrite, setOverwrite] = useState(false);
  const exists = (n: string) => lab.pack.runs.some((r) => r.id === n);
  const out = name || stem(arrays) || "imported";
  const cli = [
    `umbra import ${quote(arrays || "<arrays.npz>")}`,
    labels ? `--labels ${quote(labels)}` : "",
    labels && labelCol ? `--label-col ${labelCol}` : "",
    labels && groupCol ? `--group-col ${groupCol}` : "",
    labels && textCol ? `--text-col ${textCol}` : "",
    point ? `--point ${point}` : "",
    `--out runs/${out}`,
  ]
    .filter(Boolean)
    .join(" ");
  const go = () =>
    act(() =>
      during(async () => {
        await post("/api/runs/import", {
          tensors_path: arrays,
          labels_path: labels || undefined,
          label_col: labels && labelCol ? [labelCol] : undefined,
          group_col: labels ? groupCol || undefined : undefined,
          text_col: labels ? textCol || undefined : undefined,
          point_name: point || undefined,
          out_name: out,
          overwrite,
        });
        await lab.refresh();
        onClose();
      }),
    );
  return (
    <ModalFrame
      title="Import arrays"
      sub="from PyTorch, TransformerLens or nnsight · no GPU needed"
      onClose={onClose}
      foot={
        <>
          <span style={{ fontSize: 12.5, color: "var(--ink-3)" }}>Probe and Compare run on imported arrays without loading a model.</span>
          <span style={{ flex: 1 }} />
          <button className="ul-btn" onClick={onClose}>
            Cancel
          </button>
          <button className="ul-btn-p" disabled={busy || !arrays} onClick={go}>
            {busy ? "Importing…" : "Import"}
          </button>
        </>
      }
    >
      <Field label="Arrays" hint=".npy, .npz or .safetensors on this machine" value={arrays} onChange={setArrays} placeholder="~/work/acts/resid_gpt2_small.npz" />
      <Field label="Labels and groups" hint=".csv or .jsonl, one row per record" value={labels} onChange={setLabels} placeholder="~/work/acts/labels.jsonl" />
      {labels ? (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0,1fr))", gap: 12 }}>
          <Field label="label column" value={labelCol} onChange={setLabelCol} />
          <Field label="group column" value={groupCol} onChange={setGroupCol} />
          <Field label="text column" value={textCol} onChange={setTextCol} />
        </div>
      ) : (
        <span style={{ fontSize: 12.5, color: "var(--warn-icon)" }}>Without a labels table the run has no label to probe and no groups for the intervals.</span>
      )}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0,1fr))", gap: 12 }}>
        <Field label="Point" hint="name stored in the run" value={point} onChange={setPoint} />
        <Field label="Run name" value={name} onChange={setName} placeholder={out} />
      </div>
      <button style={{ display: "flex", alignItems: "center", gap: 7, fontSize: 13, alignSelf: "flex-start" }} aria-pressed={overwrite} onClick={() => setOverwrite(!overwrite)}>
        <span className={"ul-check" + (overwrite ? " on" : "")} />
        Replace the run if it exists
        {exists(out) ? <span style={{ color: "var(--warn-icon)" }}>· runs/{out} exists: without this the import is refused</span> : null}
      </button>
      <pre className="ul-code" style={{ margin: 0, whiteSpace: "pre-wrap" }}>
        {cli}
      </pre>
    </ModalFrame>
  );
}

// The points `umbra capture --points` takes; --dry-run prints the size on disk before anything is captured.
const POINTS: [string, string][] = [
  ["resid", "residual stream"],
  ["k", "K cache"],
  ["v", "V cache"],
  ["logits", "logits"],
];

function CaptureModal({ onClose }: { onClose: () => void }) {
  const lab = useLab();
  const act = useAction();
  const [busy, during] = useBusy();
  const [progress, setProgress] = useState<string>("");
  const model = lab.pack.model;
  const [dataset, setDataset] = useState("");
  const [labelCol, setLabelCol] = useState("label");
  const [groupCol, setGroupCol] = useState("group");
  const [pts, setPts] = useState<Record<string, boolean>>({ resid: true, k: false, v: true, logits: true });
  const [at, setAt] = useState<"last" | "mean" | "all">("last");
  const [name, setName] = useState("");
  const chosen = POINTS.map(([k]) => k).filter((k) => pts[k]);
  const out = name || [model?.name, model?.quant, stem(dataset)].filter(Boolean).join("_").toLowerCase().replace(/[^\w-]+/g, "_") || "capture";
  const cli = `umbra capture ${quote(model?.path || "<model.gguf>")} --prompts ${quote(dataset || "<dataset.jsonl>")} --points ${chosen.join(",") || "resid"} --at ${at}${labelCol ? ` --label ${labelCol}` : ""}${groupCol ? ` --group ${groupCol}` : ""} --out runs/${out}`;
  const go = () =>
    act(() =>
      during(async () => {
        await post(
          "/api/runs/capture",
          { out_name: out, prompts_path: dataset, model: model?.path, points: chosen, at, label_col: labelCol || undefined, group_col: groupCol || undefined },
          (p) => {
            const q = p as { done?: number; total?: number } | null;
            if (q?.total) setProgress(`${q.done ?? 0} of ${q.total} records`);
          },
        );
        await lab.refresh();
        onClose();
      }),
    );
  return (
    <ModalFrame
      title="Capture from GGUF"
      sub={model ? `${model.name}-${model.quant} · ${model.gpu_layers !== 0 ? "GPU" : "CPU"}` : "no model loaded · Models & Doctor"}
      onClose={onClose}
      foot={
        <>
          <span style={{ fontSize: 12.5, color: "var(--ink-3)" }}>{busy ? progress || "starting…" : "Run umbra capture … --dry-run to print the size on disk first."}</span>
          <span style={{ flex: 1 }} />
          <button className="ul-btn" onClick={onClose}>
            Cancel
          </button>
          <button className="ul-btn-p" disabled={busy || !dataset || !model} onClick={go}>
            {busy ? "Capturing…" : "Start capture"}
          </button>
        </>
      }
    >
      <Field label="Dataset" hint=".jsonl, .csv or .txt with a text column, labels and a group" value={dataset} onChange={setDataset} placeholder="~/data/capitals_cities.jsonl" />
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0,1fr))", gap: 12 }}>
        <Field label="label column" value={labelCol} onChange={setLabelCol} />
        <Field label="group column" value={groupCol} onChange={setGroupCol} />
        <Field label="Run name" value={name} onChange={setName} placeholder={out} />
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
        <span style={{ fontSize: 13, fontWeight: 600 }}>Points</span>
        <div style={{ display: "flex", gap: 18, flexWrap: "wrap" }}>
          {POINTS.map(([k, d]) => (
            <button key={k} style={{ display: "flex", alignItems: "center", gap: 7, fontSize: 13 }} aria-pressed={!!pts[k]} onClick={() => setPts({ ...pts, [k]: !pts[k] })}>
              <span className={"ul-check" + (pts[k] ? " on" : "")} />
              <span className="ul-mono">{k}</span>
              <span style={{ color: "var(--ink-3)" }}>{d}</span>
            </button>
          ))}
        </div>
      </div>
      <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
        <span style={{ fontSize: 13, fontWeight: 600 }}>Tokens</span>
        <Seg
          light
          items={[
            ["last", "last token"],
            ["mean", "mean over tokens"],
            ["all", "every token"],
          ]}
          value={at}
          onChange={setAt}
        />
      </div>
      {at === "all" ? (
        <span style={{ fontSize: 12.5, color: "var(--warn-icon)", maxWidth: "70ch" }}>
          --at all stores every token at every layer: tens of times the size of the default. Only Context &amp; KV needs it.
        </span>
      ) : null}
      <pre className="ul-code" style={{ margin: 0, whiteSpace: "pre-wrap" }}>
        {cli}
      </pre>
    </ModalFrame>
  );
}
