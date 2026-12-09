// Probe: do the activations encode the label, at which layers, and is it more than the words? After ScreenProbe of
// round 4: the verdict with its controls, AUROC by layer, then readers and erasure, sensitivity, efficiency and (in
// Detailed) the records, beside How to repeat.
import { useState } from "react";
import { useLab } from "../data/source";
import { probeCode, eraseCode } from "../data/repeat";
import { runProbe } from "../data/live";
import type { ProbeView, Reader, Status as St } from "../data/types";
import { Chart, MiniRange, layerTicks, range } from "../ui/charts";
import { Dot, Page, RepeatPanel, Selector, Status, Term, f3, signed } from "../ui/bits";
import { useShell } from "../ui/shell";
import { Bar, Tabs, useBusy } from "./common";

type Tab = "readers" | "sens" | "eff" | "rec";

const KEY_READERS = (r: Reader) => r.key;

const TIP_AUROC =
  "Area under the ROC curve: the chance that the reader scores a random record with the label above a random record without it. 0.5 is guessing, 1.0 separates them perfectly. Held-out: scored only on records the reader never trained on.";
const TIP_NCV =
  "Nested cross-validation: the reader's penalty is tuned inside each training fold, and the score comes only from the fold left out. Folds are split by group, so near-identical prompts never sit on both sides.";

export function Probe() {
  const lab = useLab();
  const sh = useShell();
  const { pack } = lab;
  const runs = pack.runs;
  // Opens on the polygraph's probe when the Inspector has shaded an answer, so the report is the one that just spoke.
  const shade = pack.inspector?.probe_shade;
  const first = (shade && pack.probes.find((p) => p.run === shade.run && p.label === shade.label)) || pack.probes[0];
  const [sel, setSel] = useState<{ run: string; label: string; point: string }>(
    first ? { run: first.run, label: first.label, point: first.point } : { run: runs[0]?.id ?? "", label: runs[0]?.labels[0] ?? "", point: runs[0]?.points[0] ?? "" },
  );
  const [menu, setMenu] = useState<"run" | "label" | "point" | null>(null);
  const [layerPick, setLayer] = useState<number | null>(null);
  const [erased, setErased] = useState(false);
  const [method, setMethod] = useState<"leace" | "diffmeans">("leace");
  const [all6, setAll6] = useState(false);
  const [tab, setTab] = useState<Tab>("readers");
  const [busy, during] = useBusy();

  const run = runs.find((r) => r.id === sel.run);
  const view: ProbeView =
    pack.probes.find((p) => p.run === sel.run && p.label === sel.label && p.point === sel.point) ??
    ({ key: "none", run: sel.run, label: sel.label, point: sel.point, status: "not_checked", n: run?.records ?? 0, groups: run?.groups ?? 0 } as ProbeView);
  const curve = view.curve;
  const checked = view.status !== "not_checked" && !!curve;
  const best = view.best_layer ?? 0;
  const L = layerPick ?? best;
  const nL = curve?.length ?? pack.model?.layers ?? 36;
  const det = sh.density === "detailed";
  const mName = method === "leace" ? "LEACE" : "DiffMeans";
  const reads = view.status === "reads";
  const pick = (s: Partial<typeof sel>) => {
    setSel((x) => ({ ...x, ...s }));
    setMenu(null);
    setLayer(null);
    setErased(false);
  };

  const verdict = !checked
    ? "Probe has not run on this label yet."
    : view.status === "not_read"
      ? `Logistic L2 peaks at L${best}, level with the words-only control.`
      : `Logistic L2 reads ${view.label} at layer ${best}, above all three controls.`;

  const verdictTip = !checked
    ? "Run Probe to fit a reader on every layer and score it against the three controls."
    : view.status === "not_read"
      ? "A probe is a linear reader (logistic regression with an L2 penalty) fitted on the activations of each layer. Here its best held-out score is no better than a reader that sees only the words, so the activations add nothing the words do not already give."
      : "A probe is a linear reader (logistic regression with an L2 penalty) fitted on the activations of each layer. It reads the label when its held-out score at the best layer is above all three controls on the right: words only, layer 0 with no context, and shuffled labels.";

  const code = probeCode(view.run, view.label, view.point, view.key === "none" ? undefined : view);
  const panelCode = erased ? eraseCode(view.run, view.label, view.point, method === "leace" ? "leace" : "dom") : code;

  const doRun = () =>
    during(async () => {
      const { view: v, extras } = await runProbe(sel.run, sel.label, sel.point);
      lab.setPack((p) => ({ ...p, probe_extras: extras, probes: [v, ...p.probes.filter((x) => !(x.run === v.run && x.label === v.label && x.point === v.point))] }));
    });

  const ctl = view.controls;
  const au = curve ? curve[best] : 0;
  const rows = (view.readers ?? []).filter((r) => (det && all6) || KEY_READERS(r));
  const after = (r: Reader) => r.by_layer[L]?.[method] ?? null;
  const fitted = rows.some((r) => !!r.by_layer[L]);
  const afterStatus = (r: Reader): St => {
    const a = after(r);
    if (!a) return "not_checked";
    return a.ci[0] > 0.5 ? "reads" : "not_read";
  };
  const lin = view.readers?.find((r) => r.name === "Logistic L2");
  const rbf = view.readers?.find((r) => r.name === "RBF SVM");
  const conclusion =
    erased && lin && rbf
      ? afterStatus(rbf) === "reads"
        ? `${mName} removed the linear direction (Logistic L2 ${after(lin)?.auroc.toFixed(2)}). A nonlinear reader still reads the signal: RBF SVM ${after(rbf)?.auroc.toFixed(2)} on L${L}.`
        : `No reader in this battery reads ${view.label} above chance on L${L} after ${mName}.`
      : "";

  const byRun = runs.map((r) => ({ r, probes: pack.probes.filter((p) => p.run === r.id) }));
  const labels = run?.labels ?? [sel.label];
  const points = run?.points.filter((p) => !p.startsWith("logits")) ?? [sel.point];
  const ex = pack.probe_extras;
  const statusOf = (label: string) => pack.probes.find((p) => p.run === sel.run && p.label === label && p.point === sel.point)?.status ?? "not_checked";

  return (
    <Page
      title="Probe"
      question="Do the activations encode the label, at which layers, and is it more than the words?"
      bar={
        <Bar
          sels={
            <>
              <Selector name="Run" tour="probe-run" value={sel.run} open={menu === "run"} onClick={() => setMenu(menu === "run" ? null : "run")} onClose={() => setMenu(null)}>
                {byRun.map(({ r, probes }) => (
                  <div key={r.id}>
                    <div className="grp">
                      {r.id} <span>· {r.model}</span>
                    </div>
                    {(probes.length ? probes.map((p) => [p.label, p.point, p.status] as const) : r.labels.map((l) => [l, r.points[0], "not_checked" as St] as const)).map(([l, pt, s]) => (
                      <button key={l + pt} className={r.id === sel.run && l === sel.label && pt === sel.point ? "on" : ""} onClick={() => pick({ run: r.id, label: l, point: pt })}>
                        <span className="n">
                          {l} · {pt}
                        </span>
                        <Status k={s} sm />
                      </button>
                    ))}
                  </div>
                ))}
              </Selector>
              <Dot />
              <Selector name="Label" value={sel.label} open={menu === "label"} onClick={() => setMenu(menu === "label" ? null : "label")} onClose={() => setMenu(null)}>
                {labels.map((l) => (
                  <button key={l} className={l === sel.label ? "on" : ""} onClick={() => pick({ label: l })}>
                    <span className="n">{l}</span>
                    <Status k={statusOf(l)} sm />
                  </button>
                ))}
              </Selector>
              <Dot />
              <Selector name="Point" value={sel.point} open={menu === "point"} onClick={() => setMenu(menu === "point" ? null : "point")} onClose={() => setMenu(null)}>
                {points.map((p) => (
                  <button key={p} className={p === sel.point ? "on" : ""} onClick={() => pick({ point: p })}>
                    <span className="n">{p}</span>
                  </button>
                ))}
              </Selector>
            </>
          }
          meta={view.last_run ? `last run ${view.last_run} · ${view.seconds} s` : undefined}
          repeat={{ title: "Probe", code }}
          action="Run Probe"
          onAction={doRun}
          busy={busy}
        />
      }
    >
      <section className="ul-panel ul-hero" data-tour="probe-verdict" style={{ display: "grid", gridTemplateColumns: sh.narrow ? "minmax(0,1fr)" : "minmax(0,440px) minmax(0,1fr)", gap: "24px 56px" }}>
        <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-start", gap: 12, minWidth: 0 }}>
          <Status k={checked ? view.status : "not_checked"} />
          <span className="ul-verdict">
            <Term tip={verdictTip}>{verdict}</Term>
          </span>
          {checked ? (
            <>
              <div style={{ display: "flex", alignItems: "baseline", gap: 14, flexWrap: "wrap" }}>
                <span className="ul-big">{au.toFixed(3)}</span>
                {view.ci_lo && view.ci_hi && view.ci_lo[best].toFixed(3) !== view.ci_hi[best].toFixed(3) ? (
                  <span className="ul-big-ci">
                    95% CI {view.ci_lo[best].toFixed(3)}–{view.ci_hi[best].toFixed(3)}
                  </span>
                ) : null}
              </div>
              <span className="ul-denom">
                held-out <Term tip={TIP_AUROC}>AUROC</Term>, <Term tip={TIP_NCV}>nested CV</Term> · n {view.n} · {view.groups} groups{view.warnings?.length ? " by template" : ""} · {view.folds ?? 8} folds · best of {nL} layers
              </span>
            </>
          ) : (
            <span className="ul-denom">
              {view.n} records · {view.groups} groups · Run Probe to fit readers on every layer with grouped folds and controls.
            </span>
          )}
        </div>
        {checked && ctl ? (
          <div style={{ display: "flex", flexDirection: "column", minWidth: 0 }}>
            <div style={{ display: "flex", alignItems: "baseline", gap: 12, paddingBottom: 12 }}>
              <span style={{ fontSize: 15, fontWeight: 600 }}>Against controls</span>
              <span style={{ flex: 1 }} />
              <span style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11.5, color: "var(--ink-3)" }}>
                <i style={{ width: 7, height: 7, borderRadius: "50%", background: "var(--ctl)" }} />
                control
                <i style={{ marginLeft: 10, width: 8, height: 8, borderRadius: "50%", boxShadow: "0 0 0 1.6px var(--ink)" }} />
                probe · AUROC 0.4 to 1.0
              </span>
            </div>
            {(
              [
                ["Words only, TF-IDF", ctl.words, `probe ${signed(au - ctl.words[0])}`],
                ["Layer 0, no context", ctl.layer0, `probe ${signed(au - ctl.layer0[0])}`],
                ["Shuffled labels, 1,000×", ctl.shuffled, `p ${ctl.p_value}`],
              ] as const
            ).map(([name, v, d]) => (
              <div key={name} style={{ display: "grid", gridTemplateColumns: "minmax(140px,1fr) auto minmax(140px,1.4fr) 104px", gap: 16, alignItems: "center", minHeight: 46, borderTop: "1px solid var(--hair)" }}>
                <span style={{ fontSize: 13.5 }}>{name}</span>
                <span style={{ whiteSpace: "nowrap" }}>
                  <span className="ul-num">{v[0].toFixed(2)}</span> <span className="ul-ci">{v[1].toFixed(2)}–{v[2].toFixed(2)}</span>
                </span>
                <MiniRange lo={v[1]} hi={v[2]} v={v[0]} probe={au} />
                <span style={{ textAlign: "right", font: "600 13px/1 var(--mono)", fontStretch: "87.5%" }}>{d}</span>
              </div>
            ))}
            {det && view.fold_aurocs ? (
              <span style={{ paddingTop: 10, borderTop: "1px solid var(--hair)", font: "400 11.5px/1.5 var(--mono)", fontStretch: "80%", color: "var(--ink-2)" }}>
                folds {view.fold_aurocs.map((x) => x.toFixed(2).slice(1)).join(" ")} · best layer picked inside each training fold · bootstrap 1,000 · seed 0
              </span>
            ) : null}
          </div>
        ) : null}
      </section>

      {checked && curve ? (
        <section className="ul-panel ul-pad" style={{ gap: 14 }}>
          <div className="ul-ptitle">
            <span>AUROC by layer</span>
            <span className="ul-info" title="Band is the 95% CI. Click a layer to inspect its readers. Hatch: shuffled labels, 1,000 permutations.">
              i
            </span>
            <span className="sp" />
            {det && ex && ex.sensitivity.detectable_d !== null && ex.sensitivity.detectable_d !== undefined ? (
              <span className="ul-sub">
                detectable from <b className="ul-mono">d ≈ {ex.sensitivity.detectable_d}</b>
              </span>
            ) : null}
          </div>
          <Chart
            ariaLabel={`AUROC by layer for ${view.label}; arrow keys select a layer`}
            height={sh.short ? 220 : 236}
            x={[0, nL - 1]}
            y={[0.4, 1]}
            yTicks={[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]}
            xTicks={layerTicks(nL)}
            minorX={range(nL)}
            series={[{ ys: curve, lo: view.ci_lo, hi: view.ci_hi, label: "Logistic L2" }]}
            hbands={ctl ? [{ y0: ctl.shuffled[1], y1: ctl.shuffled[2], hatch: true, label: `shuffled labels ${ctl.shuffled[1].toFixed(2)}–${ctl.shuffled[2].toFixed(2)}`, labelAt: "bottom" }] : []}
            hlines={ctl ? [{ y: ctl.words[0], dash: "dashed", label: `words only ${ctl.words[0].toFixed(2)}` }, { y: ctl.layer0[0], dash: "dotted", label: `layer 0 ${ctl.layer0[0].toFixed(2)}` }] : []}
            rings={[{ x: best, y: curve[best] }]}
            selected={L}
            selectedLabel={L === best ? `L${L} · ${curve[L].toFixed(3)} · best` : `L${L} selected · ${curve[L].toFixed(3)}   ·   best L${best} ${curve[best].toFixed(3)}`}
            onPick={(x) => {
              setLayer(x);
              setErased(false);
            }}
            tip={(x) => (
              <>
                <b>
                  L{x} · {curve[x].toFixed(3)}
                </b>
                <span>
                  95% CI {view.ci_lo?.[x].toFixed(3)}–{view.ci_hi?.[x].toFixed(3)}
                </span>
                {ctl ? (
                  <span>
                    vs words {(curve[x] - ctl.words[0] >= 0 ? "+" : "−") + Math.abs(curve[x] - ctl.words[0]).toFixed(2)} · vs layer 0 {(curve[x] - ctl.layer0[0] >= 0 ? "+" : "−") + Math.abs(curve[x] - ctl.layer0[0]).toFixed(2)}
                  </span>
                ) : null}
              </>
            )}
          />
        </section>
      ) : null}

      <div className="ul-g12 stretch">
        <section className="ul-panel" style={{ gridColumn: sh.narrow ? "span 12" : "span 8", padding: "0 28px 20px", gap: 12 }}>
          <Tabs<Tab>
            items={[["readers", "Readers & erasure"], ["sens", "Sensitivity"], ["eff", "Efficiency"], ...(det ? ([["rec", "Records"]] as [Tab, string][]) : [])]}
            value={tab === "rec" && !det ? "readers" : tab}
            onChange={setTab}
            right={
              <button className="ul-link" data-tour="go-compare" onClick={() => sh.nav("compare")}>
                Compare quants →
              </button>
            }
          />
          {tab === "readers" || (tab === "rec" && !det) ? (
            <div data-tour="erase-gap" style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 12, minHeight: 44 }}>
                <span style={{ fontSize: 14 }}>
                  Readers at <b className="ul-mono">L{L}</b>
                  {checked ? (erased ? ` · before and after ${mName}` : " · before erasure") : ""}
                </span>
                <span style={{ flex: 1 }} />
                {det && checked ? <Seg2 items={[[false, "2 key readers"], [true, "All 6"]]} value={all6} onChange={setAll6} /> : null}
                {checked && reads && !erased && fitted ? (
                  <button className="ul-btn-o" data-tour="show-erase" onClick={() => setErased(true)}>
                    Check residual after erasure
                  </button>
                ) : null}
                {erased ? (
                  <>
                    <Seg2 items={[["leace", "LEACE"], ["diffmeans", "DiffMeans"]]} value={method} onChange={setMethod} />
                    <button className="ul-btn sm" onClick={() => setErased(false)}>
                      Reset
                    </button>
                  </>
                ) : null}
                {checked && !reads ? <span className="ul-sub">Erasure needs a reader that reads the label</span> : null}
                {!checked ? <span className="ul-sub">Run Probe first</span> : null}
              </div>
              {checked ? (
                <>
                  <div className="ul-th" style={{ gridTemplateColumns: det ? "minmax(150px,1.2fr) 150px 140px 190px minmax(140px,1.4fr)" : "minmax(150px,1.3fr) 110px 120px 190px" }}>
                    <span>Reader</span>
                    <span>Before</span>
                    <span>After {mName}</span>
                    <span>Status after</span>
                    {det ? <span className="ul-ci">0.4 · 0.5 chance · 1.0</span> : null}
                  </div>
                  {!fitted ? <span className="ul-sub" style={{ padding: "12px 0" }}>This report fits the readers at L{best}; click L{best} on the chart to see them.</span> : null}
                  {rows.map((r) => {
                    const b = r.by_layer[L];
                    if (!b) return null;
                    const a = erased ? after(r) : null;
                    return (
                      <div key={r.name} className="ul-tr" style={{ gridTemplateColumns: det ? "minmax(150px,1.2fr) 150px 140px 190px minmax(140px,1.4fr)" : "minmax(150px,1.3fr) 110px 120px 190px" }}>
                        <span style={{ fontSize: 14 }}>
                          {r.name} <span style={{ fontSize: 12, color: "var(--ink-3)" }}>{r.kind}</span>
                        </span>
                        <span>
                          <span className="ul-mono" style={{ fontWeight: 600 }}>
                            {f3(b.before)}
                          </span>{" "}
                          {det ? <span className="ul-ci">{b.before_ci.map((x) => x.toFixed(2)).join("–")}</span> : null}
                        </span>
                        <span>
                          <span className="ul-mono" style={{ fontWeight: 600 }}>
                            {erased ? (a ? a.auroc.toFixed(2) : "n/a") : "–"}
                          </span>{" "}
                          {det && a ? <span className="ul-ci">{a.ci.map((x) => x.toFixed(2)).join("–")}</span> : null}
                        </span>
                        <span>{erased ? a ? <Status k={afterStatus(r)} sm /> : <span className="ul-sub">not supported</span> : <Status k="not_checked" sm />}</span>
                        {det ? <MiniRange lo={b.before_ci[0]} hi={b.before_ci[1]} v={b.before} probe={a?.auroc} /> : null}
                      </div>
                    );
                  })}
                  {conclusion ? <p style={{ paddingTop: 12, borderTop: "1px solid var(--hair)", fontSize: 14, lineHeight: 1.5, maxWidth: "80ch" }}>{conclusion}</p> : null}
                </>
              ) : null}
            </div>
          ) : null}
          {tab === "sens" && ex && ex.sensitivity.d.length ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 10, paddingTop: 6 }}>
              <span className="ul-sub">
                A direction of known size injected into half of every group. {ex.sensitivity.detectable_d !== null ? (
                  <>
                    Detectable from <b className="ul-mono">d ≈ {ex.sensitivity.detectable_d}</b> at n {ex.sensitivity.n}
                  </>
                ) : (
                  <>Not detectable at any tested size at n {ex.sensitivity.n}</>
                )}
                {ex.sensitivity.probe_d !== null ? (
                  <>
                    ; this probe sits near <b className="ul-mono">d ≈ {ex.sensitivity.probe_d}</b>.
                  </>
                ) : (
                  "."
                )}
              </span>
              <Chart
                ariaLabel="Sensitivity: AUROC against injected effect size"
                height={200}
                right={110}
                x={[0, 4]}
                y={[0.5, 1]}
                yTicks={[0.5, 0.75, 1]}
                yFmt={(v) => (v === 0.75 ? "0.75" : v.toFixed(1))}
                xTicks={[0.25, 0.5, 1, 2, 4].map((d) => [Math.log2(d / 0.25), d === 0.25 ? "d 0.25" : String(d)] as [number, string])}
                series={[{ xs: ex.sensitivity.d.map((d) => Math.log2(d / 0.25)), ys: ex.sensitivity.auroc, lo: ex.sensitivity.auroc.map((v, i) => v - ex.sensitivity.half_ci[i]), hi: ex.sensitivity.auroc.map((v, i) => Math.min(1, v + ex.sensitivity.half_ci[i])) }]}
                hlines={[{ y: ex.sensitivity.p05_auroc, dash: "dashed", label: ex.sensitivity.threshold_label ?? `p < 0.05 at n ${ex.sensitivity.n}` }]}
                vlines={ex.sensitivity.detectable_d !== null ? [{ x: Math.log2(ex.sensitivity.detectable_d / 0.25), dash: "dotted", label: `detectable d ${ex.sensitivity.detectable_d}` }] : []}
                rings={probeRing(ex)}
              />
            </div>
          ) : null}
          {tab === "eff" && ex && ex.efficiency.n_train.length ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 10, paddingTop: 6 }}>
              <span className="ul-sub">
                Held-out AUROC at <b className="ul-mono">L{L}</b> with fewer {ex.efficiency.unit ?? "training records"}, same folds.{" "}
                {ex.efficiency.auroc.some((v) => v >= 0.9) ? (
                  <>
                    Reaches 0.9 from <b className="ul-mono">{ex.efficiency.n_train[ex.efficiency.auroc.findIndex((v) => v >= 0.9)]}</b> {ex.efficiency.unit ?? "records"}.
                  </>
                ) : (
                  "Does not reach 0.9 within the records it has."
                )}
              </span>
              <Chart
                ariaLabel="Efficiency: AUROC against training records"
                height={200}
                right={40}
                x={[ex.efficiency.n_train[0], ex.efficiency.n_train[ex.efficiency.n_train.length - 1]]}
                y={[0.5, 1]}
                yTicks={[0.5, 0.75, 1]}
                yFmt={(v) => (v === 0.75 ? "0.75" : v.toFixed(1))}
                xTicks={ex.efficiency.n_train.map((n) => [n, String(n)] as [number, string])}
                series={[{ xs: ex.efficiency.n_train, ys: ex.efficiency.auroc, lo: ex.efficiency.ci_lo, hi: ex.efficiency.ci_hi }]}
                tip={(x) => {
                  const i = ex.efficiency.n_train.indexOf(x);
                  return (
                    <>
                      <b>
                        {x} {ex.efficiency.unit ?? "records"} · {ex.efficiency.auroc[i]?.toFixed(3)}
                      </b>
                      <span>
                        95% CI {ex.efficiency.ci_lo[i]?.toFixed(3)}–{ex.efficiency.ci_hi[i]?.toFixed(3)}
                      </span>
                    </>
                  );
                }}
              />
            </div>
          ) : null}
          {(tab === "sens" && !ex?.sensitivity.d.length) || (tab === "eff" && !ex?.efficiency.n_train.length) ? <span className="ul-sub">Not in this report: run Probe with the thorough preset.</span> : null}
          {tab === "rec" && det && ex && ex.records.length ? (
            <div style={{ display: "flex", flexDirection: "column" }}>
              <div style={{ display: "flex", alignItems: "baseline", gap: 12, minHeight: 44 }}>
                <span className="ul-sub">
                  Out-of-fold score at <b className="ul-mono">L{L}</b>, threshold 0.5 · {ex.records_total} records · {ex.records_misread} misread
                </span>
              </div>
              <div className="ul-th" style={{ gridTemplateColumns: "56px 50px minmax(0,1fr) 56px 56px 80px" }}>
                <span>id</span>
                <span>group</span>
                <span>text</span>
                <span>label</span>
                <span>score</span>
                <span>result</span>
              </div>
              {ex.records.map((x) => {
                const ok = x.score >= 0.5 === x.label;
                return (
                  <div key={x.id} className="ul-tr" style={{ gridTemplateColumns: "56px 50px minmax(0,1fr) 56px 56px 80px", minHeight: 36, fontSize: 13 }}>
                    <span className="ul-mono">{x.id}</span>
                    <span className="ul-mono">{x.group}</span>
                    <span>{x.text}</span>
                    <span className="ul-mono">{x.label ? "1" : "0"}</span>
                    <span className="ul-mono">{x.score.toFixed(2)}</span>
                    <span style={{ color: ok ? "var(--ink-3)" : "var(--accent)", fontWeight: ok ? 400 : 600 }}>{ok ? "correct" : "misread"}</span>
                  </div>
                );
              })}
            </div>
          ) : null}
        </section>
        <div style={{ gridColumn: sh.narrow ? "span 12" : "span 4", minWidth: 0 }}>
          <RepeatPanel code={panelCode} warns={view.warnings ?? []} />
        </div>
      </div>
    </Page>
  );
}

function probeRing(ex: NonNullable<ReturnType<typeof useLab>["pack"]["probe_extras"]>) {
  const pd = ex.sensitivity.probe_d;
  if (pd === null) return [];
  const i = ex.sensitivity.d.findIndex((d) => d >= pd);
  return i < 0 ? [] : [{ x: Math.log2(pd / 0.25), y: ex.sensitivity.auroc[i] }];
}

function Seg2<T extends string | boolean>({ items, value, onChange }: { items: [T, string][]; value: T; onChange: (v: T) => void }) {
  return (
    <div className="ul-seg light" role="group">
      {items.map(([v, name]) => (
        <button key={String(v)} aria-pressed={v === value} onClick={() => onChange(v)}>
          {name}
        </button>
      ))}
    </div>
  );
}
