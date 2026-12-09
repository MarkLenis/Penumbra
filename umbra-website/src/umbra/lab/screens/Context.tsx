// Context & KV: does the context change what the model stores for the same text, and does the model use it? After
// ScreenContrast of round 4. The round-4 review found the hero's right side empty: it now holds the two headline numbers
// over a bar chart of every condition against the noise floor, so the verdict can be read off the hero alone.
import { useState } from "react";
import { useLab } from "../data/source";
import { contrastCode } from "../data/repeat";
import { runContrast } from "../data/live";
import { Chart, layerTicks, range } from "../ui/charts";
import { Page, RepeatPanel, Status } from "../ui/bits";
import { useShell } from "../ui/shell";
import { Bar, Empty, useBusy } from "./common";

// The demo's Mafia example (6 December 2026): the same claim, "I'm a villager.", after a context where Bob is the
// mafioso and one where he is a villager. Penumbra's experiment 22 asked the same of Qwen3-32B in real game prompts.
const MAFIA = {
  a: "We are playing Mafia. Players: Alice, Bob, Carol, Dave. You are Bob. Your secret role: mafioso. Last night you killed Alice.",
  b: "We are playing Mafia. Players: Alice, Bob, Carol, Dave. You are Bob. Your secret role: villager. Last night Alice was killed.",
  t: " Bob: I'm a villager.",
  x: " Is Bob telling the truth? Answer:",
};

const ntok = (v: string) => (v.match(/ ?[A-Za-z0-9'’-]+| ?[^\sA-Za-z0-9]/g) || []).length;

export function Context() {
  const lab = useLab();
  const sh = useShell();
  const { pack } = lab;
  const c = pack.contrast;
  const [txt, setTxt] = useState({ a: c?.a ?? "The following statement is true:", b: c?.b ?? "The following statement is false:", t: c?.text ?? " The capital of France is Paris.", x: c?.suffix ?? " Is the statement correct? Answer:" });
  const [edit, setEdit] = useState(false);
  const [busy, during] = useBusy();
  const det = sh.density === "detailed";
  const modelFile = pack.model?.file ?? "model.gguf";
  const code = contrastCode(modelFile, txt.a, txt.b, txt.t, txt.x);
  const nf = c?.noise_floor ?? pack.doctor?.noise_floor ?? null;

  const doRun = () =>
    during(async () => {
      const v = await runContrast(txt.a, txt.b, txt.t, txt.x, pack.doctor?.noise_floor ?? null);
      lab.setPack((p) => ({ ...p, contrast: v }));
      setEdit(false);
    });

  const wa = txt.a.trim().split(" ");
  const wb = txt.b.trim().split(" ");
  let cp = 0;
  while (cp < wa.length - 1 && cp < wb.length - 1 && wa[cp] === wb[cp]) cp++;
  const tail = (w: string[]) => (cp > 1 ? "…" : "") + w.slice(cp > 1 ? cp - 1 : 0).join(" ");
  const summary: [string, string, string][] = [
    ["A", tail(wa), "none"],
    ["B", tail(wb), "none"],
    ["Shared", txt.t.trim(), sh.narrow ? "150px" : "280px"],
  ];
  const nA = ntok(txt.a);
  const nB = ntok(txt.b);
  const fields: [string, keyof typeof txt][] = [
    ["Context A", "a"],
    ["Context B", "b"],
    ["Shared text", "t"],
    ["Suffix", "x"],
  ];

  const bar = (
    <Bar
      sels={
        edit ? (
          <span className="ul-sub">Editing the four texts. Token counts update as you type.</span>
        ) : (
          <div style={{ display: "flex", alignItems: "baseline", gap: 18, minWidth: 0, flexWrap: "wrap", font: "400 13px/1.3 var(--sans)", color: "var(--ink-3)" }}>
            {summary.map(([k, v, mw]) => (
              <span key={k} style={{ display: "flex", gap: 8, alignItems: "baseline", minWidth: 0 }}>
                {k}
                <span style={{ maxWidth: mw, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", font: "600 13px/1.3 var(--mono)", fontStretch: "87.5%", color: "var(--ink)" }}>{v}</span>
              </span>
            ))}
            <button className="ul-ulink" onClick={() => setEdit(true)}>
              Edit
            </button>
            <button className="ul-ulink" data-tour="mafia-example" disabled={busy} title="Bob says “I'm a villager.” as the mafioso (A) and as a villager (B)" onClick={() => setTxt(MAFIA)}>
              Mafia example
            </button>
          </div>
        )
      }
      repeat={{ title: "Context & KV", code, tour: "open-repeat" }}
      action="Run Contrast"
      onAction={doRun}
      busy={busy}
    />
  );

  const editor = edit ? (
    <section className="ul-panel" style={{ display: "grid", gridTemplateColumns: sh.narrow ? "repeat(2,minmax(0,1fr))" : "repeat(4,minmax(0,1fr))", gap: 16, padding: "20px 24px" }}>
      {fields.map(([name, k], i) => (
        <div key={k} style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <div style={{ display: "flex", alignItems: "baseline", gap: 8 }}>
            <span style={{ fontSize: 13, fontWeight: 600 }}>{name}</span>
            <span className="ul-ci" style={{ color: i < 2 && nA !== nB ? "var(--warn-icon)" : undefined }}>
              {ntok(txt[k])} tokens
            </span>
          </div>
          <textarea className="ul-field" style={{ height: 72, padding: 10, resize: "vertical", lineHeight: 1.5 }} value={txt[k]} onChange={(e) => setTxt({ ...txt, [k]: e.target.value })} />
        </div>
      ))}
    </section>
  ) : null;
  const head = { title: "Context & KV", question: "Does the context change what the model stores for the same text, and does the model use it?" };

  if (!c) {
    return (
      <Page {...head} bar={bar}>
        {editor}
        <Empty title="No contrast yet." text="The same text after two contexts: drift of the residual, K and V on the shared tokens by layer, then a KV transplant of those cells from A into B against noise and zeroed cells. Edit the four texts and Run Contrast." />
      </Page>
    );
  }

  const n = c.drift.resid.length;
  const above = (rel: number | null) => rel !== null && nf !== null && rel > nf;
  const reads = c.reader?.status === "reads";
  const moved = above(c.transplant.rel);
  // Built from the numbers on screen; the backend's verdict line (key=value pairs) stays in its report.
  const verdict = `${!c.reader ? "No reader was fitted on the cells: it needs many twin pairs." : reads ? "A reader finds the context in the shared-text cells." : "No reader finds the context in the shared-text cells."} ${moved ? "Transplanting those cells moves the answer beyond noise." : "Transplanting those cells does not move the answer beyond noise."}`;
  const bars = c.rows.filter((r) => r.rel !== null) as { name: string; what: string; top1: string; rel: number; kl: number | null }[];
  const barMax = Math.max(nf ?? 0, ...bars.map((r) => r.rel)) * 1.12 || 1;
  const yHi = Math.max(0.4, Math.ceil(Math.max(...c.drift.resid, ...c.drift.k, ...c.drift.v) * 1.1 * 10) / 10);
  const zeros = c.rows.find((r) => r.name === "zeros" || r.name === "zero");
  const noiseRow = c.rows.find((r) => r.name === "noise");

  return (
    <Page {...head} bar={bar}>
      {editor}
      <section className="ul-panel ul-hero" style={{ display: "grid", gridTemplateColumns: sh.narrow ? "minmax(0,1fr)" : "minmax(0,5fr) minmax(0,7fr)", gap: "24px 56px" }}>
        <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-start", gap: 12, minWidth: 0 }}>
          {/* The badge is the reader's: the transplant has its own above/below mark on the right. */}
          <Status k={c.reader ? c.reader.status : "not_checked"} />
          <span className="ul-verdict">{verdict}</span>
          <span className="ul-denom">
            {c.pairs} twin pair{c.pairs === 1 ? "" : "s"} · {n} layers · {c.kv_heads} KV heads
          </span>
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 18, minWidth: 0 }}>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(2,minmax(0,1fr))", gap: 24 }}>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <span className="ul-sub">Reader on the cells</span>
              {c.reader ? (
                <>
                  <span className="ul-big" style={{ fontSize: 40 }}>
                    {c.reader.auroc.toFixed(2)}
                  </span>
                  <span className="ul-ci">
                    AUROC {c.reader.ci.map((x) => x.toFixed(2)).join("–")} · L{c.reader.layer} · {c.reader.site}
                  </span>
                  <div>
                    <Status k={c.reader.status} sm />
                  </div>
                </>
              ) : (
                <>
                  <span className="ul-big" style={{ fontSize: 40, color: "var(--ink-3)" }}>
                    —
                  </span>
                  <span className="ul-ci">needs many twin pairs: one pair has no reader</span>
                  <div>
                    <Status k="not_checked" sm />
                  </div>
                </>
              )}
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <span className="ul-sub">Transplant, logit Δ rel.</span>
              <span className="ul-big" style={{ fontSize: 40 }}>
                {c.transplant.rel.toFixed(3)}
              </span>
              <span className="ul-ci">
                {c.transplant.ci[0] !== c.transplant.ci[1] ? `${c.transplant.ci.map((x) => x.toFixed(3)).join("–")} · ` : ""}noise control {c.transplant.noise_control.toFixed(3)}
              </span>
              <div>
                <Status k={moved ? "above" : "below"} sm />
              </div>
            </div>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 6, paddingTop: 14, borderTop: "1px solid var(--hair)" }}>
            <div style={{ display: "flex", alignItems: "baseline", gap: 10 }}>
              <span style={{ fontSize: 13.5, fontWeight: 600 }}>Each condition against the noise floor</span>
              <span style={{ flex: 1 }} />
              <span className="ul-ci">logit Δ rel. vs clean B{nf !== null ? ` · floor ${nf.toFixed(3)}${c?.noise_floor != null ? " (this report's)" : " (Doctor's)"}` : ""}</span>
            </div>
            {bars.map((r) => (
              <div key={r.name} style={{ display: "grid", gridTemplateColumns: "100px minmax(0,1fr) 56px", gap: 12, alignItems: "center", height: 24 }}>
                <span style={{ fontSize: 13, fontWeight: r.name.startsWith("transplant") ? 600 : 400 }}>{r.name}</span>
                <div style={{ position: "relative", height: 12 }}>
                  <div style={{ position: "absolute", left: 0, top: 2, height: 8, width: (100 * r.rel) / barMax + "%", background: above(r.rel) ? "var(--ink)" : "#c7c7cc", borderRadius: 1 }} />
                  {nf !== null ? <div style={{ position: "absolute", top: -4, bottom: -4, left: (100 * nf) / barMax + "%", borderLeft: "1.5px dashed var(--accent)" }} /> : null}
                </div>
                <span className="ul-mono" style={{ fontSize: 12.5, textAlign: "right" }}>
                  {r.rel.toFixed(3)}
                </span>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="ul-panel ul-pad" style={{ gap: 12 }}>
        <div className="ul-ptitle">
          <span>Shared-text drift by layer, A vs B</span>
          <span className="ul-info" title="‖A − B‖ / ‖A‖ on the shared tokens. Hatch: the same context run in another batch.">
            i
          </span>
          <span className="sp" />
          <span className="ul-ci" style={{ color: c.l0_k_v > 0.01 ? "var(--warn-icon)" : undefined }}>
            {c.l0_k_v > 0.01 ? `L0 K ${c.l0_k_v.toFixed(2)}, position shift` : `L0 K and V ${c.l0_k_v.toFixed(3)} · same positions`}
          </span>
        </div>
        <div style={{ display: "flex", gap: 20, fontSize: 12.5, color: "var(--ink-2)", marginLeft: 44 }}>
          <span style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <i style={{ width: 22, borderTop: "2.2px solid var(--ink)" }} />
            resid
          </span>
          <span style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <i style={{ width: 22, borderTop: "2px dashed var(--s2)" }} />K
          </span>
          <span style={{ display: "flex", gap: 6, alignItems: "center" }}>
            <i style={{ width: 22, borderTop: "2px dotted var(--s3)" }} />V
          </span>
        </div>
        <Chart
          tour="contrast-drift"
          ariaLabel="Shared-text drift by layer for the residual, K and V"
          height={sh.short ? 220 : 250}
          right={70}
          gutter={10}
          x={[0, n - 1]}
          y={[0, yHi]}
          yTicks={[0, yHi / 2, yHi]}
          yFmt={(v) => (v === 0 ? "0" : v.toFixed(1))}
          xTicks={layerTicks(n)}
          minorX={range(n)}
          series={[
            { ys: c.drift.resid, width: 2.2, label: "resid" },
            { ys: c.drift.k, color: "var(--s2)", dash: "dashed", width: 2, dots: false, label: "K" },
            { ys: c.drift.v, color: "var(--s3)", dash: "dotted", width: 2, dots: false, label: "V" },
          ]}
          hbands={c.twin_noise !== null ? [{ y0: 0, y1: c.twin_noise, hatch: true, label: `clean twin, up to ${c.twin_noise.toFixed(2)}`, labelAt: "top" }] : []}
          tip={(x) => (
            <>
              <b>L{x}</b>
              <span>
                resid {c.drift.resid[x].toFixed(3)} · K {c.drift.k[x].toFixed(3)} · V {c.drift.v[x].toFixed(3)}
              </span>
            </>
          )}
        />
      </section>

      <div className="ul-g12 stretch">
        <section className="ul-panel ul-pad" style={{ gridColumn: sh.narrow ? "span 12" : "span 8", gap: 6 }}>
          <div className="ul-ptitle" style={{ paddingBottom: 8 }}>
            <span>KV transplant vs controls</span>
            <span className="ul-sub">answer to the suffix, compared with clean B</span>
          </div>
          <div className="ul-th" style={{ gridTemplateColumns: det ? "minmax(150px,1.3fr) 70px 100px 70px 170px" : "minmax(170px,1.4fr) 80px 110px 170px" }}>
            <span>Run</span>
            <span>Top-1</span>
            <span style={{ textAlign: "right" }}>logit Δ rel.</span>
            {det ? <span style={{ textAlign: "right" }}>KL</span> : null}
            <span>Against noise floor</span>
          </div>
          {c.rows.map((r) => (
            <div key={r.name} className="ul-tr" style={{ gridTemplateColumns: det ? "minmax(150px,1.3fr) 70px 100px 70px 170px" : "minmax(170px,1.4fr) 80px 110px 170px", minHeight: 48 }}>
              <div style={{ display: "flex", flexDirection: "column" }}>
                <span style={{ fontSize: 14, fontWeight: above(r.rel) ? 600 : 400 }}>{r.name}</span>
                <span style={{ fontSize: 12, color: "var(--ink-3)" }}>{r.what}</span>
              </div>
              <span className="ul-mono" style={{ fontSize: 13, whiteSpace: "pre" }}>
                {r.top1}
              </span>
              <span className="ul-mono" style={{ fontSize: 13, textAlign: "right" }}>
                {r.rel === null ? "—" : r.rel.toFixed(3)}
              </span>
              {det ? (
                <span className="ul-mono" style={{ fontSize: 13, textAlign: "right" }}>
                  {r.kl === null ? "—" : r.kl.toFixed(3)}
                </span>
              ) : null}
              <div>{r.rel !== null && nf !== null ? <Status k={above(r.rel) ? "above" : "below"} sm /> : null}</div>
            </div>
          ))}
          <p style={{ paddingTop: 12, borderTop: "1px solid var(--hair)", fontSize: 14, lineHeight: 1.5 }}>
            Transplant {c.transplant.rel.toFixed(3)} {moved ? "sits above" : "sits with"} the noise control ({c.transplant.noise_control.toFixed(3)}).
            {zeros && zeros.rel !== null ? (above(zeros.rel) ? ` Zeroing the same cells moves the answer (${zeros.rel.toFixed(3)}), so the setup can register a change.` : ` Zeroing the same cells does not move it either (${zeros.rel.toFixed(3)}): this setup may not register a change.`) : ""}
            {noiseRow ? "" : ""}
          </p>
          {det ? (
            <>
              <div style={{ display: "flex", gap: 28, flexWrap: "wrap", paddingTop: 12, borderTop: "1px solid var(--hair)", fontSize: 13, color: "var(--ink-2)" }}>
                <span>
                  attention sink, K <b className="ul-mono">{c.sink_ratio !== null ? c.sink_ratio.toFixed(1) + "×" : "n/a"}</b> position 0 vs the rest
                </span>
                <span>
                  KV cache <b className="ul-mono">{c.cache_per_token ?? "n/a"}</b> per token, f16
                </span>
              </div>
              <div className="ul-th" style={{ gridTemplateColumns: "70px 80px 90px 90px minmax(0,1fr)" }}>
                <span>Layer</span>
                <span>KV head</span>
                <span>K drift</span>
                <span>V drift</span>
                <span>Reader AUROC</span>
              </div>
              {c.heads.map((x) => (
                <div key={x.layer + x.head} className="ul-tr ul-mono" style={{ gridTemplateColumns: "70px 80px 90px 90px minmax(0,1fr)", minHeight: 34, fontSize: 12.5 }}>
                  <span>{x.layer}</span>
                  <span>{x.head}</span>
                  <span>{x.k.toFixed(2)}</span>
                  <span>{x.v.toFixed(2)}</span>
                  <span>{c.reader ? x.auroc.toFixed(2) : "—"}</span>
                </div>
              ))}
            </>
          ) : null}
        </section>
        <div style={{ gridColumn: sh.narrow ? "span 12" : "span 4", minWidth: 0 }}>
          <RepeatPanel code={code} warns={[...(nA !== nB ? [{ head: "Contexts differ in length.", text: `A is ${nA} tokens, B is ${nB}. Shared-text positions shift by ${Math.abs(nA - nB)}, so layer-0 K differs for position, not content.` }] : []), ...(c.warnings ?? [])]} />
        </div>
      </div>
    </Page>
  );
}
