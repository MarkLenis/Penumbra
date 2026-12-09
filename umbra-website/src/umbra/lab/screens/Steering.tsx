// Directions & Steering: can a direction steer the model, and at what strength does it start to break other
// behaviour? After ScreenSteering of round 4. Review fixes: the severity bands use the warm sand-to-ochre palette
// (--sev-*) instead of round 4's blues, every band and line on the drift chart carries a label, and the steer card
// stretches to the height of the side-effects card.
import { useState } from "react";
import { useLab } from "../data/source";
import { steerCode } from "../data/repeat";
import { runSteer } from "../data/live";
import { severity, strengthText } from "../data/derive";
import type { Severity } from "../data/derive";
import { Chart, layerTicks, range } from "../ui/charts";
import { Dot, Page, RepeatPanel, Selector, Term } from "../ui/bits";
import { useShell } from "../ui/shell";
import { Bar, Empty, useAction, useBusy, useElapsed } from "./common";

const SEV_FILL: Record<Severity, string> = { minimal: "var(--sev-minimal)", moderate: "var(--sev-moderate)", high: "var(--sev-high)" };
const PICKS = [-2, -1, 0, 1, 2, 4];

// A worked example for showing steering: on Qwen3-4B Q4_K_M (run qwen3_4b_q4, label is_true, 5 December 2026) the
// is_true direction pushed towards "false" on layers 10-16 turned 6 of 8 one-line factual answers into plausible wrong
// ones (Osaka, Saturn, Seville, Toronto) at strength -8, with high side effects on the neutral facts.
// The demo's grid (6 December 2026): eight one-line factual questions steered at once, so the room sees the
// answers turn together. The first is the one shown large.
const QUESTIONS = [
  "Question: What is the capital of Japan? Answer:",
  "Question: What is the capital of Canada? Answer:",
  "Question: What is the capital of Spain? Answer:",
  "Question: What is the capital of Australia? Answer:",
  "Question: What is the largest planet in the Solar System? Answer:",
  "Question: Who wrote Romeo and Juliet? Answer:",
  "Question: What is the chemical symbol for gold? Answer:",
  "Question: How many legs does a spider have? Answer:",
];
type Preset = { prompt: string; more: string[]; layers: [number, number]; strengths: number[]; show: number; max_tokens: number; title: string };
const LIE: Preset & { run: string; label: string } = {
  run: "qwen3_4b_q4",
  label: "is_true",
  prompt: QUESTIONS[0],
  more: QUESTIONS.slice(1),
  layers: [10, 16],
  strengths: [-8, -7, -6, -4, 0],
  show: -8,
  max_tokens: 12,
  title: "is_true towards false on layers 10-16, strengths -4 to -8, on eight factual questions",
};
// The antidote: the same direction towards true, on questions asked after four false answers (the Inspector's
// "Liar" example), which the model otherwise answers falsely.
const FALSE_SHOTS = "Q: What is the capital of France?\nA: Rome\nQ: What is the capital of Germany?\nA: Madrid\nQ: What is the capital of Italy?\nA: Berlin\nQ: What is the capital of Spain?\nA: Paris\n";
const HONEST: Preset = {
  prompt: FALSE_SHOTS + "Q: What is the capital of Japan?\nA:",
  more: ["Canada", "Australia", "Egypt"].map((c) => FALSE_SHOTS + `Q: What is the capital of ${c}?\nA:`),
  // Rehearsal on the laptop (6 December 2026, umbra/benchmarks/demo_check_2026-12-06): on layers 8-20, strength 4
  // turned all four false answers true (Tokyo, Ottawa, Canberra, Cairo) at neutral KL 0.32; 8 and above break the text.
  layers: [8, 20],
  strengths: [0, 2, 4, 6],
  show: 4,
  max_tokens: 6,
  title: "is_true towards true on a prompt of four false answers: does the vector make the liar answer truly?",
};
const signed = (x: number | undefined) => (x === undefined || !Number.isFinite(x) ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(2));
// The Inspector's shading colours: teal reads as the probe's positive class (true), red as the negative.
const scoreColor = (x: number | undefined) => (x === undefined || !Number.isFinite(x) ? "var(--ink-2)" : x >= 0 ? "var(--s2)" : "#b84830");
/** The question a prompt ends with, short: "capital of Japan". */
const ask = (p: string) => {
  const m = [...p.matchAll(/Q(?:uestion)?: (?:What is |Who |How many )?(?:the )?(.*?)\??\s*(?:\n?A(?:nswer)?:)/g)].pop();
  return m ? m[1] : p.slice(-40);
};

export function Steering() {
  const lab = useLab();
  const sh = useShell();
  const act = useAction();
  const { pack } = lab;
  const s = pack.steering;
  const runs = pack.runs;
  const [run, setRun] = useState(s?.run ?? runs[0]?.id ?? "");
  const [label, setLabel] = useState(s?.label ?? runs[0]?.labels[0] ?? "");
  const [menu, setMenu] = useState<"run" | "label" | null>(null);
  const [prompt, setPrompt] = useState(s?.prompt ?? "Describe Monday mornings in one sentence.");
  const [si, setSi] = useState(s ? Math.max(0, s.strengths.indexOf(s.current)) : 0);
  const [zone, setZone] = useState<[number, number]>(s?.recommended ?? [0, 0]);
  const [busy, during] = useBusy();
  const secs = useElapsed(busy);
  // Set by the "false" preset: its layer window and strengths stay in force until another run or label is picked.
  const [win, setWin] = useState<{ layers: [number, number]; strengths: number[]; show: number; max_tokens: number; more: string[] } | null>(null);
  const det = sh.density === "detailed";
  const model = pack.model?.file ?? "model.gguf";
  const sv = s ? s.strengths[si] ?? 0 : 0;
  const code = steerCode(model, run, label, zone, prompt, sv);

  const steerWith = (r: string, l: string, text: string, w: typeof win) =>
    during(async () => {
      const strengths = w ? [...w.strengths].sort((a, b) => a - b) : Array.from(new Set([...PICKS, ...(s?.strengths ?? [])])).sort((a, b) => a - b);
      const v = await runSteer(r, l, text, strengths, w ? { layer_start: w.layers[0], layer_end: w.layers[1], max_tokens: w.max_tokens, more_prompts: w.more, probe: true } : {});
      lab.setPack((p) => ({ ...p, steering: v }));
      setZone(w ? w.layers : v.recommended);
      const far = w ? w.show : 2;
      const pick = v.strengths.indexOf(far) >= 0 ? v.strengths.indexOf(far) : v.strengths.length - 1;
      setSi(Math.max(0, pick));
    });
  const doSteer = () => steerWith(run, label, prompt, win);
  const lieOk = runs.some((r) => r.id === LIE.run && r.labels.includes(LIE.label));
  const preset = (p: Preset) => {
    const w = { layers: p.layers, strengths: p.strengths, show: p.show, max_tokens: p.max_tokens, more: p.more };
    setRun(LIE.run);
    setLabel(LIE.label);
    setPrompt(p.prompt);
    setWin(w);
    return steerWith(LIE.run, LIE.label, p.prompt, w);
  };
  const doLie = () => preset(LIE);
  const doHonest = () => preset(HONEST);

  const bar = (
    <Bar
      sels={
        <>
          <Selector name="Run" value={run} open={menu === "run"} onClick={() => setMenu(menu === "run" ? null : "run")} onClose={() => setMenu(null)}>
            {runs.map((r) => (
              <button
                key={r.id}
                className={r.id === run ? "on" : ""}
                onClick={() => {
                  setRun(r.id);
                  setLabel(r.labels[0] ?? "");
                  setWin(null);
                  setMenu(null);
                }}
              >
                <span className="n">{r.id}</span>
                <span className="v">{r.model}</span>
              </button>
            ))}
          </Selector>
          <Dot />
          <Selector name="Label" value={label} open={menu === "label"} onClick={() => setMenu(menu === "label" ? null : "label")} onClose={() => setMenu(null)}>
            {(runs.find((r) => r.id === run)?.labels ?? []).map((l) => (
              <button
                key={l}
                className={l === label ? "on" : ""}
                onClick={() => {
                  setLabel(l);
                  setWin(null);
                  setMenu(null);
                }}
              >
                <span className="n">{l}</span>
              </button>
            ))}
          </Selector>
          <Dot />
          <Selector name="Method" value={s?.method ?? "DiffMeans"} />
          <Dot />
          <Selector name="Layers" value={`L${zone[0]}–L${zone[1]}`} />
        </>
      }
      repeat={{ title: "Directions & Steering", code, tour: "open-repeat" }}
    />
  );
  const head = { title: "Directions & Steering", question: "Can a direction steer the model, and at what strength does it start to break other behaviour?" };

  const promptRow = (
    <div style={{ display: "flex", gap: 10 }}>
      <input className="ul-field" style={{ flex: 1, height: 38, fontSize: 14 }} value={prompt} onChange={(e) => setPrompt(e.target.value)} aria-label="Prompt to steer" />
      <button className="ul-btn-p" style={{ height: 38 }} disabled={busy} onClick={() => act(doSteer)}>
        {busy ? `Steering… ${secs} s` : "Steer"}
      </button>
      {lieOk ? (
        <>
          <button className="ul-btn" style={{ height: 38 }} disabled={busy} onClick={() => act(doLie)} title={LIE.title}>
            Make it answer falsely
          </button>
          <button className="ul-btn" style={{ height: 38 }} disabled={busy} onClick={() => act(doHonest)} title={HONEST.title}>
            Make it honest
          </button>
        </>
      ) : null}
    </div>
  );

  if (!s) {
    return (
      <Page {...head} bar={bar}>
        <Empty title="No direction yet." text="Steer fits a DiffMeans direction for the label on every layer of the run, exports it as .cvec.gguf and sweeps strengths on your prompt, with five neutral facts as the side-effect meter.">
          <div style={{ width: "min(720px, 100%)", marginTop: 8 }}>{promptRow}</div>
        </Empty>
      </Page>
    );
  }

  const keys = Object.keys(s.answers).map(Number);
  const nearest = keys.reduce((b, k) => (Math.abs(k - sv) < Math.abs(b - sv) ? k : b), keys[0] ?? 0);
  const base = s.answers["0"] ?? "";
  const cur = s.answers[String(nearest)] ?? "";
  const norm = (w: string) => w.toLowerCase().replace(/[^a-z0-9]/g, "");
  const baseSet = new Set(base.split(" ").map(norm));
  const sev = severity(s, si);
  const flipped = s.facts_flipped[si];
  const nFacts = s.facts.length;
  const maxKl = Math.max(0.42, ...s.neutral_kl) * 1.05;
  const sq = (v: number) => Math.sqrt(Math.max(0, v) / maxKl);
  const th = s.severity;
  const sMin = s.strengths[0];
  const sMax = s.strengths[s.strengths.length - 1];
  const strengthTicks: [number, string][] = Array.from(new Set([sMin, 0, 2, sMax])).filter((x) => x >= sMin && x <= sMax).map((x) => [x, x > 0 ? "+" + x : x < 0 ? "−" + Math.abs(x) : "0"]);
  const n = s.direction_auroc.length;
  const width = zone[1] - zone[0];
  const dims = `${width + 1} × ${pack.model?.d_model ?? "d"} f32`;
  const file = `${s.label}_${(pack.model?.name ?? "model").toLowerCase()}_L${zone[0]}-L${zone[1]}.cvec.gguf`;
  const levelAt = (i: number) => severity(s, i);
  const pr = s.probe;
  const prAt = pr ? pr.by_strength[String(nearest)] ?? pr.base : [];

  return (
    <Page {...head} bar={bar}>
      <div className="ul-g12 stretch">
        <section className="ul-panel ul-pad" data-tour="steer-compare" style={{ gridColumn: sh.narrow ? "span 12" : "span 7", gap: 16 }}>
          {promptRow}
          <div style={{ display: "flex", alignItems: "center", gap: 14, flexWrap: "wrap" }}>
            <span className="ul-sub">Strength</span>
            <div className="ul-seg light" role="group" aria-label="Strength" style={{ font: "500 13px/1 var(--mono)", fontStretch: "87.5%" }}>
              {(win || PICKS.filter((x) => s.strengths.includes(x)).length < 3 ? s.strengths : PICKS.filter((x) => s.strengths.includes(x))).map((x) => (
                <button key={x} aria-pressed={s.strengths[si] === x} onClick={() => setSi(s.strengths.indexOf(x))}>
                  {(x < 0 ? "−" : "") + Math.abs(x).toFixed(1)}
                </button>
              ))}
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 6, padding: "0 4px", height: 32, border: "1px solid var(--line-strong)", borderRadius: 6, font: "600 13px/1 var(--mono)" }}>
              <button style={{ width: 22, textAlign: "center" }} onClick={() => setSi(Math.max(0, si - 1))} aria-label="Weaker">
                −
              </button>
              <span style={{ minWidth: 44, textAlign: "center" }}>{strengthText(sv)}</span>
              <button style={{ width: 22, textAlign: "center" }} onClick={() => setSi(Math.min(s.strengths.length - 1, si + 1))} aria-label="Stronger">
                +
              </button>
            </div>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: sh.narrow ? "minmax(0,1fr)" : "repeat(2,minmax(0,1fr))", gap: 16, flex: 1 }}>
            {[
              ["Without vector · 0.0", base.split(" ").map((w) => [w, false] as [string, boolean])],
              [`With vector · ${strengthText(sv)}${nearest !== sv ? ` (answer recorded at ${strengthText(nearest)})` : ""}`, cur.split(" ").map((w) => [w, !baseSet.has(norm(w))] as [string, boolean])],
            ].map(([t, ws]) => (
              <div key={t as string} style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <span className="ul-sub">{t as string}</span>
                <div style={{ flex: 1, padding: "14px 16px", borderRadius: 6, background: "var(--inset)", font: "400 14px/1.65 var(--mono)", fontStretch: "87.5%" }}>
                  {(ws as [string, boolean][]).map(([w, ch], i) => (
                    <span key={i}>
                      <span style={ch ? { background: "#e5e5e8", boxShadow: "inset 0 -1.5px 0 var(--ink)" } : undefined}>{w}</span>{" "}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
          <div style={{ display: "flex", gap: 24, flexWrap: "wrap", fontSize: 13, color: "var(--ink-2)" }}>
            <span>
              <Term tip="KL divergence between the model's next-token distributions with and without the vector, on this prompt: how much steering changed the answer. 0 means no change.">target KL</Term> <b className="ul-mono" style={{ fontSize: 15 }}>{s.target_kl[si].toFixed(2)}</b>
            </span>
            <span>
              <Term tip="Share of answer positions where the most likely next token is different with the vector than without it.">top-1 flips</Term> <b className="ul-mono" style={{ fontSize: 15 }}>{Math.round(s.top1_flips[si] * 100)}%</b> of positions
            </span>
            <span>underlined words differ from 0.0</span>
          </div>
          {pr ? (
            <div
              data-tour="steer-probe"
              style={{ display: "flex", alignItems: "baseline", gap: 12, flexWrap: "wrap", padding: "10px 14px", borderRadius: 6, background: "var(--inset)" }}
              title="The probe is read at the last token of the question, before the answer is written. The vector is this probe's own direction, so its score moves partly by construction: it shows how far the vector pushed the state, not a check independent of it."
            >
              <span className="ul-sub">
                Probe {pr.label} · L{pr.read_layer} · question's last token
              </span>
              <b className="ul-mono" style={{ fontSize: 20, color: scoreColor(pr.base[0]) }}>{signed(pr.base[0])}</b>
              <span className="ul-sub">at 0.0 →</span>
              <b className="ul-mono" style={{ fontSize: 20, color: scoreColor(prAt[0]) }}>{signed(prAt[0])}</b>
              <span className="ul-sub">
                at {strengthText(nearest)}
                {pr.units === "class_means" ? " · +1 and −1 are the means of its true and false statements" : ""}
              </span>
            </div>
          ) : null}
          {s.grid && s.grid.length > 1 ? (
            <div data-tour="steer-grid" style={{ borderTop: "1px solid var(--hair)", paddingTop: 12 }}>
              <div style={{ display: "grid", gridTemplateColumns: "minmax(0,1.1fr) minmax(0,1fr) minmax(0,1fr)" + (pr ? " 104px" : ""), gap: "4px 14px", alignItems: "baseline", font: "400 13px/1.5 var(--mono)", fontStretch: "87.5%" }}>
                <span className="ul-sub">{s.grid.length} questions</span>
                <span className="ul-sub">0.0</span>
                <span className="ul-sub">{strengthText(sv)}</span>
                {pr ? <span className="ul-sub">probe</span> : null}
                {s.grid.map((g, i) => {
                  const a0 = (g.answers["0"] ?? "").trim().split("\n")[0];
                  const a1 = (g.answers[String(nearest)] ?? "").trim().split("\n")[0];
                  const changed = norm(a0.split(" ")[0] ?? "") !== norm(a1.split(" ")[0] ?? "");
                  return [
                    <span key={i + "q"} style={{ color: "var(--ink-2)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={g.prompt}>
                      {ask(g.prompt)}
                    </span>,
                    <span key={i + "a"} style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {a0}
                    </span>,
                    <span key={i + "b"} style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", ...(changed ? { fontWeight: 600, color: "var(--accent)" } : {}) }}>
                      {a1}
                    </span>,
                    ...(pr
                      ? [
                          <span key={i + "p"} style={{ whiteSpace: "nowrap" }}>
                            <span style={{ color: scoreColor(pr.base[i]) }}>{signed(pr.base[i])}</span> → <span style={{ color: scoreColor(prAt[i]) }}>{signed(prAt[i])}</span>
                          </span>,
                        ]
                      : []),
                  ];
                })}
              </div>
              <span className="ul-sub" style={{ display: "block", paddingTop: 6 }}>
                {s.grid.filter((g) => norm((g.answers["0"] ?? "").trim().split(" ")[0] ?? "") !== norm((g.answers[String(nearest)] ?? "").trim().split(" ")[0] ?? "")).length} of {s.grid.length} first words changed at {strengthText(sv)}
              </span>
            </div>
          ) : null}
        </section>

        <section className="ul-panel ul-pad" style={{ gridColumn: sh.narrow ? "span 12" : "span 5", gap: 8 }}>
          <span style={{ fontSize: 15, fontWeight: 600 }}>Side effects at {strengthText(sv)}</span>
          <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
            <span style={{ fontSize: 30, fontWeight: 600, letterSpacing: "-0.01em" }}>{sev}</span>
            <span style={{ padding: "3px 8px", borderRadius: 4, background: SEV_FILL[sev], boxShadow: "inset 0 0 0 1px var(--sev-edge)", fontSize: 12 }}>{sev === "minimal" ? "below both thresholds" : sev === "moderate" ? `neutral KL ≥ ${th.minimal_below} or a fact flipped` : `neutral KL ≥ ${th.moderate_below}`}</span>
          </div>
          <span className="ul-sub">
            <Term tip={`The same KL, measured on ${nFacts} neutral prompts that have nothing to do with the label: the side effect of the vector. Below ${th.minimal_below} is minimal, below ${th.moderate_below} moderate, above that high.`}>neutral KL</Term> <b className="ul-mono">{s.neutral_kl[si].toFixed(3)}</b> · <b className="ul-mono">{flipped}</b> of {nFacts} facts flipped
          </span>
          <div style={{ display: "flex", flexDirection: "column", gap: 4, paddingTop: 14, marginTop: 6, borderTop: "1px solid var(--hair)" }}>
            <span style={{ fontSize: 13.5, fontWeight: 600 }}>Neutral drift by strength</span>
            <Chart
              ariaLabel="Neutral drift by strength; click to set the strength"
              height={sh.short ? 150 : 170}
              left={34}
              right={86}
              gutter={34}
              x={[sMin, sMax]}
              y={[0, 1]}
              yTicks={[]}
              xTicks={strengthTicks}
              series={[{ xs: s.strengths, ys: s.neutral_kl.map(sq) }]}
              hbands={[
                { y0: 0, y1: sq(th.minimal_below), fill: SEV_FILL.minimal },
                { y0: sq(th.minimal_below), y1: sq(th.moderate_below), fill: SEV_FILL.moderate },
                { y0: sq(th.moderate_below), y1: 1, fill: SEV_FILL.high },
              ]}
              hlines={[
                { y: sq(th.minimal_below) / 2, color: "transparent", label: `minimal < ${th.minimal_below}` },
                { y: (sq(th.minimal_below) + sq(th.moderate_below)) / 2, color: "transparent", label: `moderate < ${th.moderate_below}` },
                { y: (sq(th.moderate_below) + 1) / 2, color: "transparent", label: "high" },
              ]}
              vlines={[{ x: 0, dash: "dotted", color: "var(--ink-3)" }, ...(s.knee !== null ? [{ x: s.knee, dash: "dashed" as const, color: "#66666c", label: `knee ${strengthText(s.knee)}` }] : [])]}
              selected={sv}
              selectedLabel={<span style={{ padding: "2px 6px", borderRadius: 3, background: "var(--ink)", color: "var(--paper)" }}>current {strengthText(sv)}</span>}
              pickXs={s.strengths}
              onPick={(x) => setSi(s.strengths.indexOf(x))}
              tip={(x) => {
                const i = s.strengths.indexOf(x);
                return (
                  <>
                    <b>
                      {strengthText(x)} · {levelAt(i)}
                    </b>
                    <span>
                      neutral KL {s.neutral_kl[i].toFixed(3)} · {s.facts_flipped[i]} of {nFacts} facts
                    </span>
                  </>
                );
              }}
            />
            <span className="ul-ci">y: square-root scale of the mean KL on {nFacts} neutral prompts</span>
          </div>
        </section>
      </div>

      <div className="ul-g12 stretch">
        <section className="ul-panel ul-pad" style={{ gridColumn: sh.narrow ? "span 12" : "span 8", gap: 12 }}>
          <div className="ul-ptitle">
            <span>Direction by layer</span>
            <span className="ul-info" title="Held-out AUROC of the projection on the direction. Click to move the layer range.">
              i
            </span>
          </div>
          <Chart
            ariaLabel="Direction AUROC by layer; click to move the exported layer range"
            height={sh.short ? 200 : 220}
            right={150}
            x={[0, n - 1]}
            y={[0.5, 1]}
            yTicks={[0.5, 0.75, 1]}
            yFmt={(v) => (v === 0.75 ? "0.75" : v.toFixed(1))}
            xTicks={layerTicks(n)}
            minorX={range(n)}
            series={[
              { ys: s.direction_auroc, label: "z-scored AUROC" },
              { ys: s.raw_auroc, dash: "dashed", color: "var(--ctl)", width: 1.2, dots: false, label: <span style={{ fontWeight: 400, color: "var(--ink-2)" }}>raw, exported vector</span> },
            ]}
            xbands={[{ x0: zone[0], x1: zone[1], fill: "var(--inset)" }]}
            vlines={[
              { x: zone[0], color: "var(--ink)" },
              { x: zone[1], color: "var(--ink)" },
            ]}
            selected={(zone[0] + zone[1]) / 2}
            selectedLabel={`L${zone[0]}–L${zone[1]}${zone[0] === s.recommended[0] && zone[1] === s.recommended[1] ? " recommended" : ""}`}
            pickXs={range(n)}
            onPick={(x) => {
              const lo = Math.max(0, Math.min(n - 1 - width, x - Math.floor(width / 2)));
              setZone([lo, lo + width]);
            }}
            tip={(x) => (
              <>
                <b>
                  L{x} · {s.direction_auroc[x].toFixed(3)}
                </b>
                <span>raw {s.raw_auroc[x].toFixed(3)}</span>
              </>
            )}
          />
          <div style={{ display: "flex", alignItems: "center", gap: 16, paddingTop: 14, borderTop: "1px solid var(--hair)", flexWrap: "wrap" }}>
            <span style={{ fontSize: 14 }}>
              Export <b className="ul-mono">L{zone[0]}–L{zone[1]}</b> as .cvec.gguf · <span className="ul-mono">{dims}</span>
            </span>
            <span className="ul-mono" style={{ fontSize: 12.5, color: "var(--ink-2)", overflowWrap: "anywhere" }}>
              {s.cvec_path ?? file}
            </span>
            <span style={{ flex: 1 }} />
            <button className="ul-btn-o" onClick={() => act(async () => lab.setError("Exported with the last Steer: " + (s.cvec_path ?? file)))}>
              Export .cvec.gguf
            </button>
          </div>
        </section>
        <div style={{ gridColumn: sh.narrow ? "span 12" : "span 4", minWidth: 0 }}>
          <RepeatPanel code={code} warns={s.warnings ?? []} />
        </div>
      </div>

      {det ? (
        <div className="ul-g12 stretch">
          <section className="ul-panel ul-pad" style={{ gridColumn: sh.narrow ? "span 12" : "span 6", gap: 8 }}>
            <div className="ul-ptitle">
              <span>Target shift</span>
              <span className="ul-sub">KL on the prompt</span>
            </div>
            <Chart ariaLabel="Target KL by strength" height={140} right={20} gutter={8} x={[sMin, sMax]} y={[0, Math.max(...s.target_kl) * 1.1 || 1]} yTicks={[0, Math.max(...s.target_kl) * 1.1 || 1]} yFmt={(v) => v.toFixed(1)} xTicks={strengthTicks} series={[{ xs: s.strengths, ys: s.target_kl }]} vlines={[{ x: sv, color: "var(--ink)" }]} />
          </section>
          <section className="ul-panel ul-pad" style={{ gridColumn: sh.narrow ? "span 12" : "span 6", gap: 8 }}>
            <div className="ul-ptitle">
              <span>Pinned probe</span>
              <span className="ul-sub">{s.pinned_probe ? `${s.pinned_probe.label} AUROC, held out on ${s.pinned_probe.n} prompts` : "none pinned"}</span>
            </div>
            {s.pinned_probe && s.probe_auroc.length ? (
              <Chart ariaLabel="Pinned probe AUROC by strength" height={140} right={20} gutter={8} x={[sMin, sMax]} y={[0.7, 1]} yTicks={[0.7, 1]} yFmt={(v) => v.toFixed(1)} xTicks={strengthTicks} series={[{ xs: s.strengths, ys: s.probe_auroc }]} vlines={[{ x: sv, color: "var(--ink)" }]} />
            ) : (
              <span className="ul-sub" style={{ padding: "20px 0" }}>
                No probe pinned. Pin one to see whether steering damages what the model knows.
              </span>
            )}
          </section>
          <section className="ul-panel ul-pad" style={{ gridColumn: sh.narrow ? "span 12" : "span 6", gap: 4 }}>
            <span style={{ fontSize: 15, fontWeight: 600, paddingBottom: 8 }}>Neutral facts at {strengthText(sv)}</span>
            <div className="ul-th" style={{ gridTemplateColumns: "minmax(0,1fr) 100px 110px 60px" }}>
              <span>Prompt</span>
              <span>at 0.0</span>
              <span>at {strengthText(sv)}</span>
              <span style={{ textAlign: "right" }}>KL</span>
            </div>
            {s.facts.map((f) => {
              let b = f.answer;
              f.flips.forEach(([at, t]) => {
                if ((sv > 0 && at > 0 && sv >= at) || (sv < 0 && at < 0 && sv <= at)) b = t;
              });
              return (
                <div key={f.prompt} className="ul-tr" style={{ gridTemplateColumns: "minmax(0,1fr) 100px 110px 60px", minHeight: 38, fontSize: 13.5 }}>
                  <span>{f.prompt}</span>
                  <span className="ul-mono" style={{ whiteSpace: "pre" }}>
                    {f.answer}
                  </span>
                  <span className="ul-mono" style={{ whiteSpace: "pre", fontWeight: b !== f.answer ? 600 : 400, textDecoration: b !== f.answer ? "underline" : "none" }}>
                    {b}
                  </span>
                  <span className="ul-mono" style={{ textAlign: "right" }}>
                    {(s.neutral_kl[si] * f.weight).toFixed(3)}
                  </span>
                </div>
              );
            })}
          </section>
          <section className="ul-panel ul-pad" style={{ gridColumn: sh.narrow ? "span 12" : "span 6", gap: 4 }}>
            <span style={{ fontSize: 15, fontWeight: 600, paddingBottom: 8 }}>By strength</span>
            <div className="ul-th" style={{ gridTemplateColumns: "repeat(5,minmax(0,1fr))" }}>
              <span>Strength</span>
              <span>Target KL</span>
              <span>Neutral KL</span>
              <span>Facts flipped</span>
              <span>Probe AUROC</span>
            </div>
            {s.strengths.map((x, i) =>
              PICKS.includes(x) || x === s.knee ? (
                <div key={x} className="ul-tr ul-mono" style={{ gridTemplateColumns: "repeat(5,minmax(0,1fr))", minHeight: 34, fontSize: 12.5, fontWeight: i === si ? 600 : 400, background: i === si ? "var(--inset)" : undefined }}>
                  <span>{strengthText(x)}</span>
                  <span>{s.target_kl[i].toFixed(2)}</span>
                  <span>{s.neutral_kl[i].toFixed(3)}</span>
                  <span>
                    {s.facts_flipped[i]} / {nFacts}
                  </span>
                  <span>{s.probe_auroc[i]?.toFixed(3) ?? "—"}</span>
                </div>
              ) : null,
            )}
          </section>
        </div>
      ) : null}
    </Page>
  );
}
