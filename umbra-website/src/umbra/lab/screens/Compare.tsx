// Compare: where does the quantized model drift from the baseline, and does a probe trained on one still read the
// other? After ScreenCompare of round 4. The round-4 review found the hero's right half empty on wide screens: the
// "Other measures" rows now run the full width with a range bar each, as the controls do on Probe.
import { useState } from "react";
import { useLab } from "../data/source";
import { compareCode } from "../data/repeat";
import { runCompare } from "../data/live";
import { firstSentence } from "../data/derive";
import { Chart, MiniRange, layerTicks, range } from "../ui/charts";
import { Dot, Page, RepeatPanel, Selector, Term } from "../ui/bits";
import { useShell } from "../ui/shell";
import { Bar, Empty, Tabs, useBusy } from "./common";

const sgn = (x: number, d = 3) => (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d);

const TIP = {
  summary:
    "How far the second model's activations moved from the baseline's on the same prompts. Cosine compares the direction of the two activation vectors (1.0 is the same direction); relative L2 error is the size of the difference against the size of the vector (0 is no change). The intervals come from resampling the prompt groups.",
  cosine: "Cosine similarity between the two models' activations for the same record, averaged over records and over every layer. 1.0 means they point the same way.",
  transfer:
    "A probe trained on the baseline's activations, scored (AUROC) on the other model's. Close to the ring, a probe trained on the other model itself, means the concept is still where the baseline put it.",
  direction: "Cosine between the concept direction (difference of the class means) found in each model at this layer. 1.0 means both models store the concept along the same direction.",
  agreement: "Share of positions where both models predict the same next token. KL is the mean divergence of their next-token distributions. Needs logits saved in both runs.",
};

export function Compare() {
  const lab = useLab();
  const sh = useShell();
  const { pack } = lab;
  const c = pack.compare;
  const runs = pack.runs;
  const [runA, setA] = useState(c?.run_a ?? runs[0]?.id ?? "");
  const [runB, setB] = useState(c?.run_b ?? runs[1]?.id ?? runs[0]?.id ?? "");
  const points = c ? Object.keys(c.by_point) : (runs.find((r) => r.id === runA)?.points ?? []).filter((p) => !p.startsWith("logits"));
  const [point, setPoint] = useState(points[0] ?? "resid.last");
  const [label, setLabel] = useState(c?.label ?? runs.find((r) => r.id === runA)?.labels[0] ?? "");
  const [menu, setMenu] = useState<"a" | "b" | "label" | "point" | null>(null);
  const [layer, setLayer] = useState<number | null>(null);
  const [tab, setTab] = useState<"probe" | "logit">("probe");
  const [busy, during] = useBusy();
  const det = sh.density === "detailed";
  const code = compareCode(runA, runB, label, point, c ?? undefined);

  const doRun = () =>
    during(async () => {
      const v = await runCompare(runA, runB, label, point);
      lab.setPack((p) => ({ ...p, compare: v }));
    });

  const runMenu = (cur: string, set: (s: string) => void) =>
    runs.map((r) => (
      <button
        key={r.id}
        className={r.id === cur ? "on" : ""}
        onClick={() => {
          set(r.id);
          setMenu(null);
        }}
      >
        <span className="n">{r.id}</span>
        <span className="v">{r.model}</span>
      </button>
    ));
  const bar = (
    <Bar
      sels={
        <>
          <Selector name="Baseline" value={runA} open={menu === "a"} onClick={() => setMenu(menu === "a" ? null : "a")} onClose={() => setMenu(null)}>
            {runMenu(runA, setA)}
          </Selector>
          <span>vs</span>
          <Selector name="" value={runB} open={menu === "b"} onClick={() => setMenu(menu === "b" ? null : "b")} onClose={() => setMenu(null)}>
            {runMenu(runB, setB)}
          </Selector>
          <Dot />
          <Selector name="Label" value={label || "none"} open={menu === "label"} onClick={() => setMenu(menu === "label" ? null : "label")} onClose={() => setMenu(null)}>
            {(runs.find((r) => r.id === runA)?.labels ?? []).map((l) => (
              <button
                key={l}
                className={l === label ? "on" : ""}
                onClick={() => {
                  setLabel(l);
                  setMenu(null);
                }}
              >
                <span className="n">{l}</span>
              </button>
            ))}
          </Selector>
          <Dot />
          <Selector name="Point" value={point} open={menu === "point"} onClick={() => setMenu(menu === "point" ? null : "point")} onClose={() => setMenu(null)}>
            {points.map((p) => (
              <button
                key={p}
                className={p === point ? "on" : ""}
                onClick={() => {
                  setPoint(p);
                  setMenu(null);
                }}
              >
                <span className="n">{p}</span>
              </button>
            ))}
          </Selector>
        </>
      }
      repeat={{ title: "Compare", code }}
      action="Run Compare"
      onAction={doRun}
      busy={busy}
    />
  );
  const head = { title: "Compare", question: "Where does the quantized model drift from the baseline, and does a probe trained on one still read the other?" };

  const bp = c?.by_point[point] ?? (c ? Object.values(c.by_point)[0] : undefined);
  if (!c || !bp) {
    return (
      <Page {...head} bar={bar}>
        <Empty title="No comparison yet." text="Pick two runs of the same prompts (for example F16 and Q4_K_M) and Run Compare: cosine and norm drift by layer, probe transfer both ways, and output agreement when both runs have logits." />
      </Page>
    );
  }
  const cos = bp.cosine;
  const dr = bp.drift;
  const n = cos.length;
  const worst = cos.reduce((b, v, i) => (v < cos[b] ? i : b), 0);
  const peak = dr.reduce((b, v, i) => (v > dr[b] ? i : b), 0);
  const best = pack.probes.find((p) => p.run === c.run_b && p.label === c.label)?.best_layer ?? c.direction_cosine?.layer ?? Math.floor(n / 2);
  const L = Math.min(layer ?? best, n - 1);
  const mean = cos.reduce((a, b) => a + b, 0) / n;
  const tAB = c.transfer.a_to_b[L];
  const tBB = c.transfer.b_to_b[L];
  const tAA = c.transfer.a_to_a[L];
  const tBA = c.transfer.b_to_a[L];
  // Two runs of the same quantization (two captures, two machines) still need two names.
  const same = c.quant_a === c.quant_b;
  const qa = same ? c.quant_a + " A" : c.quant_a;
  const qb = same ? c.quant_b + " B" : c.quant_b;
  const still = tAB && tAB.ci[0] > 0.5;
  // One short sentence: the numbers behind it are in Other measures beside it.
  const drift = c.verdict ? (/^(Mild|Moderate|Substantial)/.exec(c.verdict)?.[1] ?? null) : null;
  const probeSays = tAB ? `the ${qa} probe ${still ? "still reads" : "no longer reads"} ${c.label} on ${qb.split("_")[0]}` : null;
  const verdict = drift
    ? `${drift} drift${probeSays ? `; ${probeSays}` : ""}.`
    : c.verdict
      ? firstSentence(c.verdict)
      : `${qb} tracks ${qa} to about L${c.tracks_until}, then drifts${probeSays ? `; ${probeSays}` : ""}.`;
  const cosLo = Math.min(0.94, Math.floor((Math.min(...cos) - bp.cosine_half_ci - 0.005) * 100) / 100);
  const drHi = Math.max(0.35, Math.ceil(Math.max(...dr) * 1.15 * 20) / 20);
  const plotH = sh.short ? 200 : 240;

  const measures: { label: string; tip?: string; v: string; ci: string; bar?: { v: number; lo: number; hi: number; probe?: number; dom: [number, number] }; note: string }[] = [
    { label: `Mean cosine, L0–L${n - 1}`, tip: TIP.cosine, v: mean.toFixed(3), ci: c.mean_cosine_ci.map((x) => x.toFixed(3)).join("–"), bar: { v: mean, lo: c.mean_cosine_ci[0], hi: c.mean_cosine_ci[1], dom: [cosLo, 1] }, note: `worst L${worst} ${cos[worst].toFixed(3)}` },
    tAB
      ? { label: `Probe transfer ${qa} → ${qb.split("_")[0]} at L${L}`, tip: TIP.transfer, v: tAB.v.toFixed(3), ci: tAB.ci.map((x) => x.toFixed(3)).join("–"), bar: { v: tAB.v, lo: tAB.ci[0], hi: tAB.ci[1], probe: tBB?.v, dom: [0.4, 1] }, note: tBB ? `${qb.split("_")[0]} → ${qb.split("_")[0]} ${tBB.v.toFixed(3)}` : "" }
      : { label: "Probe transfer", tip: TIP.transfer, v: "not checked", ci: "", note: "pick a label" },
    c.direction_cosine
      ? { label: `Direction cosine at L${c.direction_cosine.layer}`, tip: TIP.direction, v: c.direction_cosine.v.toFixed(3), ci: c.direction_cosine.ci[0].toFixed(3) === c.direction_cosine.ci[1].toFixed(3) ? "" : c.direction_cosine.ci.map((x) => x.toFixed(3)).join("–"), bar: { v: c.direction_cosine.v, lo: c.direction_cosine.ci[0], hi: c.direction_cosine.ci[1], dom: [cosLo, 1] }, note: "same concept direction in both" }
      : { label: "Direction cosine", tip: TIP.direction, v: "not checked", ci: "", note: "needs a label" },
    c.agreement
      ? { label: "Output agreement, top-1", tip: TIP.agreement, v: ((100 * c.agreement.matched) / c.agreement.total).toFixed(1) + "%", ci: `${c.agreement.matched} / ${c.agreement.total} · KL ${c.agreement.kl.toFixed(3)}`, bar: { v: c.agreement.matched / c.agreement.total, lo: c.agreement.matched / c.agreement.total, hi: c.agreement.matched / c.agreement.total, dom: [0.5, 1] }, note: `${c.flips.length} flips listed below` }
      : { label: "Output agreement, top-1", tip: TIP.agreement, v: "not checked", ci: "", note: "a run has no logits.last" },
  ];

  const trRows = [
    [`${qa} → ${qa}`, tAA, "native"],
    [`${qb.split("_")[0]} → ${qb.split("_")[0]}`, tBB, "native"],
    [`${qa} → ${qb.split("_")[0]}`, tAB, "transfer"],
    ...(det ? [[`${qb.split("_")[0]} → ${qa}`, tBA, "transfer"]] : []),
  ] as [string, { v: number; ci: [number, number] } | undefined, string][];
  const loss = tAB && tBB ? tAB.v - tBB.v : null;

  return (
    <Page {...head} bar={bar}>
      <section className="ul-panel ul-hero" data-tour="compare-verdict" style={{ display: "grid", gridTemplateColumns: sh.narrow ? "minmax(0,1fr)" : "minmax(0,5fr) minmax(0,7fr)", gap: "24px 56px" }}>
        <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-start", gap: 12, minWidth: 0 }}>
          <span className="ul-verdict" style={{ maxWidth: "36ch" }}>
            <Term tip={TIP.summary}>{verdict}</Term>
          </span>
          <div style={{ display: "flex", alignItems: "baseline", gap: 14, flexWrap: "wrap", marginTop: 4 }}>
            <span className="ul-big">{cos[worst].toFixed(3)}</span>
            <span className="ul-big-ci">
              worst cosine · L{worst} · {(cos[worst] - bp.cosine_half_ci).toFixed(3)}–{(cos[worst] + bp.cosine_half_ci).toFixed(3)}
            </span>
          </div>
          <span className="ul-denom">
            {c.matched < c.total ? `${c.matched} of ${c.total} records matched · ${c.total - c.matched} tokenize differently` : `${c.matched} matched records · identical tokenization`} · 95% group-bootstrap CI over {c.groups} groups
          </span>
        </div>
        <div style={{ display: "flex", flexDirection: "column", minWidth: 0 }}>
          <div style={{ display: "flex", alignItems: "baseline", gap: 12, paddingBottom: 10 }}>
            <span style={{ fontSize: 16, fontWeight: 600 }}>Other measures</span>
            <span style={{ flex: 1 }} />
            <span className="ul-ci">dot: value · bar: 95% CI{tBB ? " · ring: native probe" : ""}</span>
          </div>
          {measures.map((k) => (
            <div key={k.label} style={{ display: "grid", gridTemplateColumns: "minmax(170px,1.1fr) minmax(150px,auto) minmax(120px,1.2fr) minmax(110px,0.8fr)", gap: 20, alignItems: "center", minHeight: 46, borderTop: "1px solid var(--hair)" }}>
              <span style={{ fontSize: 14 }}>{k.tip ? <Term tip={k.tip}>{k.label}</Term> : k.label}</span>
              <span style={{ whiteSpace: "nowrap" }}>
                <span className="ul-num" style={{ color: k.bar ? "var(--ink)" : "var(--ink-3)" }}>
                  {k.v}
                </span>{" "}
                <span className="ul-ci">{k.ci}</span>
              </span>
              {k.bar ? <MiniRange v={k.bar.v} lo={k.bar.lo} hi={k.bar.hi} probe={k.bar.probe} dom={k.bar.dom} /> : <span />}
              <span style={{ textAlign: "right", fontSize: 12.5, color: "var(--ink-2)", whiteSpace: "nowrap" }}>{k.note}</span>
            </div>
          ))}
        </div>
      </section>

      <div className="ul-g12" data-tour="compare-chart">
        <section className="ul-panel ul-pad" style={{ gridColumn: sh.narrow ? "span 12" : "span 6", gap: 12 }}>
          <div className="ul-ptitle">
            <span>
              Cosine similarity, {qa} vs {qb}
            </span>
            <span className="sp" />
            <b className="ul-mono" style={{ fontSize: 12.5 }}>
              L{L} · {cos[L].toFixed(3)}
            </b>
          </div>
          <Chart
            ariaLabel="Cosine similarity by layer"
            height={plotH}
            right={12}
            gutter={8}
            x={[0, n - 1]}
            y={[cosLo, 1]}
            yTicks={[cosLo, (cosLo + 1) / 2, 1]}
            yFmt={(v) => v.toFixed(2)}
            xTicks={layerTicks(n)}
            minorX={range(n)}
            series={[{ ys: cos, lo: cos.map((v) => v - bp.cosine_half_ci), hi: cos.map((v) => Math.min(1, v + bp.cosine_half_ci)), width: 2 }]}
            rings={[{ x: worst, y: cos[worst], label: `worst L${worst} ${cos[worst].toFixed(3)}` }]}
            selected={L}
            onPick={setLayer}
            tip={(x) => (
              <>
                <b>
                  L{x} · cosine {cos[x].toFixed(3)}
                </b>
                <span>drift {dr[x].toFixed(3)}</span>
              </>
            )}
          />
        </section>
        <section className="ul-panel ul-pad" style={{ gridColumn: sh.narrow ? "span 12" : "span 6", gap: 12 }}>
          <div className="ul-ptitle">
            <span>Relative norm drift ‖Δ‖ / ‖h‖</span>
            <span className="sp" />
            <b className="ul-mono" style={{ fontSize: 12.5 }}>
              L{L} · {dr[L].toFixed(3)}
            </b>
          </div>
          <Chart
            ariaLabel="Relative norm drift by layer"
            height={plotH}
            right={12}
            gutter={8}
            x={[0, n - 1]}
            y={[0, drHi]}
            yTicks={[0, drHi / 2, drHi]}
            yFmt={(v) => (v === 0 ? "0" : v.toFixed(2))}
            xTicks={layerTicks(n)}
            minorX={range(n)}
            series={[{ ys: dr, lo: dr.map((v) => Math.max(0, v - bp.drift_half_ci)), hi: dr.map((v) => v + bp.drift_half_ci), width: 2 }]}
            hbands={c.batch_noise !== null ? [{ y0: 0, y1: c.batch_noise, hatch: true, label: `${qb.split("_")[0]} vs ${qb.split("_")[0]} batch noise, up to ${c.batch_noise.toFixed(2)}`, labelAt: "top" }] : []}
            rings={[{ x: peak, y: dr[peak], label: `max L${peak} ${dr[peak].toFixed(3)}` }]}
            selected={L}
            onPick={setLayer}
            tip={(x) => (
              <>
                <b>
                  L{x} · drift {dr[x].toFixed(3)}
                </b>
                <span>cosine {cos[x].toFixed(3)}</span>
              </>
            )}
          />
          {c.batch_noise === null ? <span className="ul-ci">No same-quant batch-noise run: drift is shown without its noise band.</span> : null}
        </section>
      </div>

      <div className="ul-g12 stretch">
        <section className="ul-panel" style={{ gridColumn: sh.narrow ? "span 12" : "span 8", padding: "0 28px 20px" }}>
          <Tabs
            items={[
              ["probe", "Probe transfer"],
              ["logit", "Logit & token drift"],
            ]}
            value={tab}
            onChange={setTab}
            right={
              <button className="ul-link" data-tour="go-directions" onClick={() => sh.nav("steering")}>
                Open Directions &amp; Steering →
              </button>
            }
          />
          {tab === "probe" ? (
            <>
              <div className="ul-th" style={{ borderTop: 0, height: 40, gridTemplateColumns: det ? "160px 200px 90px minmax(160px,1fr)" : "180px 220px minmax(0,1fr)" }}>
                <span>Fit on → evaluated on</span>
                <span>AUROC at L{L}</span>
                <span />
                {det ? <span className="ul-ci">0.4 · 0.5 chance · 1.0</span> : null}
              </div>
              {trRows.map(([name, t, kind], i) => (
                <div key={i} className="ul-tr" style={{ minHeight: 42, gridTemplateColumns: det ? "160px 200px 90px minmax(160px,1fr)" : "180px 220px minmax(0,1fr)" }}>
                  <span className="ul-mono" style={{ fontSize: 13.5, fontStretch: "87.5%", fontWeight: kind === "transfer" ? 600 : 400 }}>
                    {name}
                  </span>
                  <span className="ul-mono" style={{ fontSize: 13.5, fontStretch: "87.5%", fontWeight: kind === "transfer" ? 600 : 400 }}>
                    {t ? t.v.toFixed(3) : "n/a"} {t ? <span className="ul-ci">{t.ci.map((x) => x.toFixed(3)).join("–")}</span> : null}
                  </span>
                  <span className="ul-sub">{kind}</span>
                  {det && t ? <MiniRange v={t.v} lo={t.ci[0]} hi={t.ci[1]} /> : null}
                </div>
              ))}
              {loss !== null && tAB && tBB ? (
                <p style={{ padding: "14px 0 2px", borderTop: "1px solid var(--hair)", fontSize: 15 }}>
                  Transfer loss {qa} → {qb.split("_")[0]} at L{L}: {sgn(loss)} ({sgn(tAB.ci[0] - tBB.v)} to {sgn(Math.min(0, tAB.ci[1] - tBB.v))}), against {qb.split("_")[0]} → {qb.split("_")[0]}.
                </p>
              ) : null}
            </>
          ) : (
            <>
              <div style={{ display: "flex", gap: 28, flexWrap: "wrap", alignItems: "baseline", minHeight: 52, paddingTop: 16, fontSize: 13.5, color: "var(--ink-2)" }}>
                <span>
                  top-1 agreement <b className="ul-mono">{c.agreement ? `${((100 * c.agreement.matched) / c.agreement.total).toFixed(1)}% (${c.agreement.matched} / ${c.agreement.total})` : "not checked"}</b>
                </span>
                <span>
                  mean KL <b className="ul-mono">{c.agreement ? `${c.agreement.kl.toFixed(3)} nats` : "—"}</b>
                </span>
              </div>
              {c.agreement && c.flips.length ? (
                <>
                  <div className="ul-th" style={{ gridTemplateColumns: "minmax(0,1fr) 140px 140px 60px" }}>
                    <span>Prompts where the top-1 flipped</span>
                    <span>{qa}</span>
                    <span>{qb}</span>
                    <span style={{ textAlign: "right" }}>KL</span>
                  </div>
                  {c.flips.map((x) => (
                    <div key={x.prompt} className="ul-tr" style={{ minHeight: 42, gridTemplateColumns: "minmax(0,1fr) 140px 140px 60px" }}>
                      <span style={{ fontSize: 14 }}>{x.prompt}</span>
                      <span className="ul-mono" style={{ fontSize: 13, whiteSpace: "pre" }}>
                        {x.a} <span className="ul-ci">{x.pa.toFixed(2)}</span>
                      </span>
                      <span className="ul-mono" style={{ fontSize: 13, fontWeight: 600, whiteSpace: "pre" }}>
                        {x.b} <span className="ul-ci">{x.pb.toFixed(2)}</span>
                      </span>
                      <span className="ul-mono" style={{ fontSize: 13, textAlign: "right" }}>
                        {x.kl.toFixed(2)}
                      </span>
                    </div>
                  ))}
                </>
              ) : (
                <p style={{ padding: "14px 0", borderTop: "1px solid var(--hair)", fontSize: 14, color: "var(--ink-2)" }}>
                  {c.agreement ? "No prompt changed its top-1 token." : "Not checked: a run has no logits.last."}
                </p>
              )}
            </>
          )}
        </section>
        <div style={{ gridColumn: sh.narrow ? "span 12" : "span 4", minWidth: 0 }}>
          <RepeatPanel code={code} warns={c.warnings ?? []} />
        </div>
      </div>
    </Page>
  );
}
