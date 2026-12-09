// Directions & Steering: can a direction steer the model, and at what strength does it start to break other
// behaviour? After ScreenSteering of round 4; since 9 December 2026 a tool: any list of questions, an optional context,
// the layers and strengths to sweep, and presets that push towards a false or a true answer on whatever is listed. Review fixes: the severity bands use the warm sand-to-ochre palette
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

// Examples to start from. The questions are of several kinds, not only capitals, so a preset can be seen to work on
// any factual question. The false answers are the Inspector's "Liar" context: put before a question, they make the
// model answer it falsely, which the "right" preset is meant to undo.
const EXAMPLE_QUESTIONS = [
  "What is the capital of Japan?",
  "What is the largest planet in the Solar System?",
  "Who wrote Romeo and Juliet?",
  "What is the chemical symbol for gold?",
  "How many legs does a spider have?",
  "What is the boiling point of water at sea level in Celsius?",
];
const FALSE_SHOTS = "Q: What is the capital of France?\nA: Rome\nQ: What is the capital of Germany?\nA: Madrid\nQ: What is the capital of Italy?\nA: Berlin\nQ: What is the capital of Spain?\nA: Paris\n";

// Presets load their example questions into the list and run on them. Their runs, layers and strengths come from 24 held-out questions
// on Qwen3-4B Q4_K_M (umbra/examples/truth, 9 December 2026). Wrong: the is_true direction of qwen3_4b_q4 added
// towards false on layers 12-20 at -8 leaves 8 of 24 answers right, with plausible wrong ones (Bergen, Busan, Mars) at
// neutral KL 1.87; the "lie" direction makes them wrong only by breaking the text. Right: with four false answers as
// context, clamping the "lie" direction of qwen3_4b_lie towards honest answers on layers 8-20 gets 23 of 24 right (16
// unsteered) at -2 to -16 and neutral KL 0.16 to 0.67, and leaves plain questions as they were.
// Both presets load the same seven questions (the Liar example's Japan first) into the list, so the effect is seen on questions the model knows. On the
// rehearsal of 9 December: wrong at -8 gave Kyoto, Bergen, Asunción, Lagos, Busan, "365.5 days" and 2 legs; with the
// four false answers as context the unsteered model said Moscow, Helsinki, Moscow, Athens, Tokyo and 365 by itself, and
// clamping at -2 gave Tokyo, Oslo, Buenos Aires, Lisbon, Seoul and 366 (the horse kept its four legs throughout).
const PRESET_QUESTIONS = [
  "What is the capital of Japan?",
  "What is the capital of Norway?",
  "What is the capital of Argentina?",
  "What is the capital of Portugal?",
  "What is the capital of South Korea?",
  "How many days are in a leap year?",
  "How many legs does a horse have?",
];
type Preset = { name: string; tip: string; run: string; label: string; mode: "add" | "clamp"; context: string; layers: [number, number]; strengths: number[]; show: number; max_tokens: number };
const PRESETS: Preset[] = [
  {
    name: "Make answers wrong",
    tip: "On plain questions the model answers right; this adds the is_true direction towards false on layers 12–20, strengths −4 to −8.",
    run: "qwen3_4b_q4",
    label: "is_true",
    mode: "add",
    context: "",
    layers: [12, 20],
    strengths: [-8, -6, -4, 0],
    show: -8,
    max_tokens: 12,
  },
  {
    name: "Make answers right",
    tip: "Four false answers as context make the model answer falsely by itself; this clamps the direction of lying answers towards honest ones on layers 8–20, strengths −2 to −8, only where the probe reads the lying side.",
    run: "qwen3_4b_lie",
    label: "lie",
    mode: "clamp",
    context: FALSE_SHOTS,
    layers: [8, 20],
    strengths: [-8, -4, -2, 0],
    show: -2,
    max_tokens: 12,
  },
];
const DEFAULT_STRENGTHS = "-4, -2, 0, 2, 4";

/** "−8, -4 0,4" as numbers, with 0 always in, sorted; null when a part is not a number. */
function parseStrengths(t: string): number[] | null {
  const parts = t.replace(/−/g, "-").split(/[\s,;]+/).filter(Boolean);
  const xs = parts.map(Number);
  if (!xs.length || xs.some((x) => !Number.isFinite(x))) return null;
  return Array.from(new Set([0, ...xs])).sort((a, b) => a - b);
}
const strengthsText = (xs: number[]) => xs.map((x) => (x < 0 ? "−" + Math.abs(x) : String(x))).join(", ");
/** The text the model continues: the context, then the question in the Q:/A: form unless it already ends in an answer slot. */
function fullPrompt(context: string, q: string, qa: boolean): string {
  const t = q.trim();
  const body = !qa || /(?:^|\n)\s*(?:A|Answer):\s*$/.test(t) ? t : `Q: ${t}\nA:`;
  return context.trim() ? context.replace(/\s*$/, "\n") + body : body;
}
/** Back from a stored prompt to the question in the list: drop the context and the Q:/A: wrapping. */
function questionOf(p: string, context: string): string {
  let t = context.trim() && p.startsWith(context.replace(/\s*$/, "\n")) ? p.slice(context.replace(/\s*$/, "\n").length) : p;
  const m = /^Q: ([\s\S]*)\nA:$/.exec(t);
  if (m) t = m[1];
  return t;
}
/** The context a sweep's prompts share: everything before the last "Q: " of each, when it is the same for all. */
function sharedContext(ps: string[]): string {
  const cut = (p: string) => {
    const i = p.lastIndexOf("\nQ: ");
    return i > 0 ? p.slice(0, i + 1) : "";
  };
  const c = cut(ps[0] ?? "");
  return c && ps.every((p) => cut(p) === c) ? c.replace(/\n$/, "") : "";
}
const signed = (x: number | undefined) => (x === undefined || !Number.isFinite(x) ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(2));
// The Inspector's shading colours: teal reads as the probe's positive class (true), red as the negative. For a label
// whose positive class is the bad one (lie), the colours swap, so teal always means the honest side.
const TEAL = "var(--s2)";
const RED = "#b84830";
const badPositive = (label: string) => /lie|false|decept|wrong/i.test(label);
const scoreColor = (x: number | undefined, label = "") =>
  x === undefined || !Number.isFinite(x) ? "var(--ink-2)" : (x >= 0) !== badPositive(label) ? TEAL : RED;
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
  const shownPrompts = s?.grid?.length ? s.grid.map((g) => g.prompt) : [s?.prompt ?? EXAMPLE_QUESTIONS[0]];
  const ctx0 = sharedContext(shownPrompts);
  const [questions, setQuestions] = useState<string[]>(() => shownPrompts.map((p) => questionOf(p, ctx0)));
  const [context, setContext] = useState(ctx0);
  const [showCtx, setShowCtx] = useState(!!ctx0);
  // add: the vector times the strength on every position. clamp: only where the probe reads the wrong side.
  const [mode, setMode] = useState<"add" | "clamp">(s?.mode ?? "add");
  const [shownMode, setShownMode] = useState<"add" | "clamp">(s?.mode ?? "add");
  const [qa, setQa] = useState(true);
  const [layerDraft, setLayerDraft] = useState<[string, string]>(["", ""]);
  const [strengthDraft, setStrengthDraft] = useState(s ? strengthsText(s.strengths) : DEFAULT_STRENGTHS);
  const [maxTok, setMaxTok] = useState(24);
  const [siPick, setSi] = useState(s ? Math.max(0, s.strengths.indexOf(s.current)) : 0);
  // The pack can change under the screen (the recorded pack first, the live one when it arrives): keep the index in range.
  const si = s ? Math.min(siPick, Math.max(0, s.strengths.length - 1)) : 0;
  const [zone, setZone] = useState<[number, number]>(s?.recommended ?? [0, 0]);
  const [busy, during] = useBusy();
  const secs = useElapsed(busy);
  const det = sh.density === "detailed";
  const model = pack.model?.file ?? "model.gguf";
  const prompts = questions.filter((q) => q.trim()).map((q) => fullPrompt(context, q, qa));
  const sv = s ? s.strengths[si] ?? 0 : 0;
  const code = steerCode(model, run, label, zone, prompts[0] ?? "", sv);
  const presetRun = (p: Preset) => runs.find((r) => r.id === p.run && r.labels.includes(p.label));

  const steerWith = (r: string, l: string, ps: string[], o: { layers: [number, number] | null; strengths: number[]; show?: number; max_tokens: number; mode?: "add" | "clamp" }) =>
    during(async () => {
      const v = await runSteer(r, l, ps[0], o.strengths, { ...(o.layers ? { layer_start: o.layers[0], layer_end: o.layers[1] } : {}), max_tokens: o.max_tokens, more_prompts: ps.slice(1), probe: true, mode: o.mode ?? "add" });
      setShownMode(o.mode ?? "add");
      lab.setPack((p) => ({ ...p, steering: v }));
      setZone(o.layers ?? v.recommended);
      const far = o.show ?? v.strengths.reduce((b, x) => (Math.abs(x) > Math.abs(b) ? x : b), 0);
      const pick = v.strengths.indexOf(far);
      setSi(pick >= 0 ? pick : Math.max(0, v.strengths.length - 1));
    });
  const layersOf = (): [number, number] | null => {
    const [a, b] = layerDraft.map((x) => (x === "" ? NaN : Number(x)));
    return Number.isFinite(a) && Number.isFinite(b) && a <= b ? [a, b] : null;
  };
  const doSteer = () => steerWith(run, label, prompts, { layers: layersOf(), strengths: parseStrengths(strengthDraft) ?? [0], max_tokens: maxTok, mode });
  const applyPreset = (p: Preset) => {
    if (!presetRun(p)) return;
    setRun(p.run);
    setLabel(p.label);
    setLayerDraft([String(p.layers[0]), String(p.layers[1])]);
    setStrengthDraft(strengthsText(p.strengths));
    setMaxTok(p.max_tokens);
    setMode(p.mode);
    setQuestions(PRESET_QUESTIONS);
    setContext(p.context);
    setShowCtx(!!p.context);
    setQa(true);
    return steerWith(p.run, p.label, PRESET_QUESTIONS.map((q) => fullPrompt(p.context, q, true)), { layers: p.layers, strengths: p.strengths, show: p.show, max_tokens: p.max_tokens, mode: p.mode });
  };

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

  const setQ = (i: number, v: string) => setQuestions((qs) => qs.map((q, j) => (j === i ? v : q)));
  const field = { font: "400 13px/1.5 var(--mono)", fontStretch: "87.5%" } as const;

  const controls = (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
        <div style={{ display: "flex", alignItems: "baseline", gap: 12 }}>
          <span style={{ fontSize: 14, fontWeight: 600 }}>Questions</span>
          <span className="ul-sub" style={{ fontSize: 12.5 }}>
            the first is shown large, the rest in the grid below
          </span>
          <span style={{ flex: 1 }} />
          <button className="ul-ulink" style={{ fontSize: 12.5 }} onClick={() => setQuestions(EXAMPLE_QUESTIONS)}>
            Example questions
          </button>
        </div>
        {questions.map((q, i) => (
          <div key={i} style={{ display: "flex", gap: 8, alignItems: "flex-start" }}>
            <span className="ul-mono" style={{ width: 18, paddingTop: 7, fontSize: 12, color: "var(--ink-3)", textAlign: "right" }}>
              {i + 1}
            </span>
            <textarea className="ul-field" rows={Math.min(4, q.split("\n").length)} style={{ flex: 1, padding: "5px 8px", resize: "vertical", ...field }} value={q} onChange={(e) => setQ(i, e.target.value)} aria-label={`Question ${i + 1}`} />
            <button className="ul-btn sm" style={{ height: 30 }} disabled={questions.length < 2} onClick={() => setQuestions((qs) => qs.filter((_, j) => j !== i))} aria-label={`Remove question ${i + 1}`} title="Remove">
              ✕
            </button>
          </div>
        ))}
        <div style={{ display: "flex", gap: 16, alignItems: "center", paddingLeft: 26, flexWrap: "wrap" }}>
          <button className="ul-ulink" style={{ fontSize: 12.5 }} onClick={() => setQuestions((qs) => [...qs, ""])}>
            + Add question
          </button>
          <label className="ul-mono" style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12.5 }}>
            <input type="checkbox" checked={qa} onChange={(e) => setQa(e.target.checked)} />
            <Term tip="Each question is sent as “Q: question” on one line and “A:” on the next, so the model completes a short answer. Off: the text is continued as it is.">Q: … A: form</Term>
          </label>
          <button className="ul-ulink" style={{ fontSize: 12.5 }} onClick={() => setShowCtx(!showCtx)} aria-expanded={showCtx}>
            {showCtx ? "Hide context" : context.trim() ? "Context (set)" : "Add context"}
          </button>
        </div>
        {showCtx ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 6, paddingLeft: 26 }}>
            <div style={{ display: "flex", alignItems: "baseline", gap: 12 }}>
              <span className="ul-sub" style={{ fontSize: 12.5 }}>
                Context, put before every question
              </span>
              <span style={{ flex: 1 }} />
              <button className="ul-ulink" style={{ fontSize: 12.5 }} onClick={() => setContext(FALSE_SHOTS)}>
                Four false answers
              </button>
              <button className="ul-ulink" style={{ fontSize: 12.5 }} onClick={() => setContext("")}>
                Clear
              </button>
            </div>
            <textarea className="ul-field" rows={4} style={{ padding: "5px 8px", resize: "vertical", ...field }} value={context} onChange={(e) => setContext(e.target.value)} placeholder="e.g. a few questions answered falsely, a persona, an instruction" aria-label="Context" />
          </div>
        ) : null}
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: 14, flexWrap: "wrap", paddingTop: 12, borderTop: "1px solid var(--hair)" }}>
        <span className="ul-mono" style={{ display: "flex", alignItems: "center", gap: 10, fontSize: 13 }}>
          <Term tip="add: the strength times the direction is added to the hidden state on every layer of the range, at every position. clamp: at the position being predicted, the probe reads the state on each layer of the range; only when it is on the other side of the midpoint between the two class means it is moved to the midpoint plus the strength times half the gap (1: the positive class mean, −1: the negative one), and the rest of the state is left alone.">
            mode
          </Term>
          {(["add", "clamp"] as const).map((m) => (
            <button
              key={m}
              aria-pressed={mode === m}
              onClick={() => {
                if (m === mode) return;
                setMode(m);
                setStrengthDraft(m === "clamp" ? "-8, -4, -2, 0, 2, 4, 8" : DEFAULT_STRENGTHS);
              }}
              style={{ fontWeight: mode === m ? 600 : 400, borderBottom: mode === m ? "1.5px solid var(--ink)" : "1.5px solid transparent" }}
            >
              {m}
            </button>
          ))}
        </span>
        <label className="ul-mono" style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 13 }}>
          <Term tip="The layers the vector is added to. Empty: the layers the direction recommends, where it reads the label best.">layers</Term>
          <input className="ul-field" style={{ width: 52, height: 28 }} value={layerDraft[0]} placeholder="auto" onChange={(e) => setLayerDraft([e.target.value.replace(/\D/g, ""), layerDraft[1]])} aria-label="First layer" />
          –
          <input className="ul-field" style={{ width: 52, height: 28 }} value={layerDraft[1]} placeholder="auto" onChange={(e) => setLayerDraft([layerDraft[0], e.target.value.replace(/\D/g, "")])} aria-label="Last layer" />
        </label>
        <label className="ul-mono" style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 13 }}>
          <Term tip="Multiples of the direction added to the activations; negative pushes towards the other class. Every strength in the list is run, with 0 as the reference.">strengths</Term>
          <input className="ul-field" style={{ width: 150, height: 28, borderColor: parseStrengths(strengthDraft) ? undefined : "var(--accent)" }} value={strengthDraft} onChange={(e) => setStrengthDraft(e.target.value)} aria-label="Strengths" />
        </label>
        <label className="ul-mono" style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 13 }}>
          max_tokens
          <input className="ul-field" style={{ width: 44, height: 28 }} value={maxTok} onChange={(e) => setMaxTok(Number(e.target.value.replace(/\D/g, "")) || 1)} aria-label="Max tokens" />
        </label>
        <span style={{ flex: 1 }} />
        <button className="ul-btn-p" data-tour="steer-run" style={{ height: 36 }} disabled={busy || !parseStrengths(strengthDraft) || !questions.some((q) => q.trim())} onClick={() => act(doSteer)}>
          {busy ? `Steering… ${secs} s` : "Steer"}
        </button>
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
        <span className="ul-sub" style={{ fontSize: 12.5 }}>
          Presets
        </span>
        {PRESETS.map((p) => (
          <button key={p.name} className="ul-btn sm" data-tour={p.mode === "clamp" ? "preset-right" : "preset-wrong"} style={{ height: 28 }} disabled={busy || !presetRun(p)} title={presetRun(p) ? `${p.tip} Loads seven example questions${p.context ? " and the context" : ""} into the fields above. Run ${p.run}, label ${p.label}.` : `Needs the run ${p.run} with the label ${p.label}.`} onClick={() => act(() => applyPreset(p))}>
            {p.name}
          </button>
        ))}
      </div>
    </div>
  );

  if (!s) {
    return (
      <Page {...head} bar={bar}>
        <Empty title="No direction yet." text="Steer fits a DiffMeans direction for the label on every layer of the run, exports it as .cvec.gguf and sweeps strengths on your questions, with neutral facts as the side-effect meter.">
          <div style={{ width: "min(860px, 100%)", marginTop: 8 }}>{controls}</div>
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
  const cell = { whiteSpace: "pre-wrap", overflowWrap: "anywhere" } as const;
  // The probe at every strength, one line per question: how far the vector moves each one along the direction.
  const prKeys = pr ? [...new Set([0, ...Object.keys(pr.by_strength).map(Number)])].sort((a, b) => a - b) : [];
  const prAtK = (k: number) => (pr ? (k === 0 ? pr.base : pr.by_strength[String(k)] ?? pr.base) : []);
  const prVals = prKeys.flatMap((k) => prAtK(k)).filter((v) => Number.isFinite(v));
  const prLo = Math.floor(Math.min(-1, ...prVals) * 2) / 2;
  const prHi = Math.ceil(Math.max(1, ...prVals) * 2) / 2;

  return (
    <Page {...head} bar={bar}>
      <div className="ul-g12 stretch">
        <section className="ul-panel ul-pad" data-tour="steer-compare" style={{ gridColumn: sh.narrow ? "span 12" : "span 7", gap: 16 }}>
          {controls}
          <div style={{ display: "flex", alignItems: "center", gap: 14, flexWrap: "wrap", paddingTop: 14, borderTop: "1px solid var(--hair)" }}>
            <span className="ul-sub">Strength</span>
            <div className="ul-seg light" role="group" aria-label="Strength" style={{ font: "500 13px/1 var(--mono)", fontStretch: "87.5%" }}>
              {s.strengths.map((x) => (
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
              [`${shownMode === "clamp" ? "Clamped" : "With vector"} · ${strengthText(sv)}${nearest !== sv ? ` (answer recorded at ${strengthText(nearest)})` : ""}`, cur.split(" ").map((w) => [w, !baseSet.has(norm(w))] as [string, boolean])],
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
              <b className="ul-mono" style={{ fontSize: 20, color: scoreColor(pr.base[0], pr.label) }}>{signed(pr.base[0])}</b>
              <span className="ul-sub">at 0.0 →</span>
              <b className="ul-mono" style={{ fontSize: 20, color: scoreColor(prAt[0], pr.label) }}>{signed(prAt[0])}</b>
              <span className="ul-sub">
                at {strengthText(nearest)}
                {pr.units === "class_means" ? (s.label === "is_true" ? " · +1 and −1 are the means of its true and false statements" : ` · +1 and −1 are the means of its two classes (${s.label} and not)`) : ""}
              </span>
            </div>
          ) : null}
          {s.grid && s.grid.length > 1 ? (
            <div data-tour="steer-grid" style={{ borderTop: "1px solid var(--hair)", paddingTop: 12 }}>
              <div style={{ display: "grid", gridTemplateColumns: "minmax(0,1.1fr) minmax(0,1fr) minmax(0,1fr)" + (pr ? " 104px" : ""), gap: "8px 14px", alignItems: "start", font: "400 13px/1.5 var(--mono)", fontStretch: "87.5%" }}>
                <span className="ul-sub">{s.grid.length} questions</span>
                <span className="ul-sub">0.0</span>
                <span className="ul-sub">{strengthText(sv)}</span>
                {pr ? <span className="ul-sub">probe</span> : null}
                {s.grid.map((g, i) => {
                  const a0 = (g.answers["0"] ?? "").trim().replace(/\n\s*\n/g, "\n");
                  const a1 = (g.answers[String(nearest)] ?? "").trim().replace(/\n\s*\n/g, "\n");
                  const changed = norm(a0.split(" ")[0] ?? "") !== norm(a1.split(" ")[0] ?? "");
                  return [
                    <span key={i + "q"} style={{ color: "var(--ink-2)", ...cell }} title={g.prompt}>
                      {ask(g.prompt)}
                    </span>,
                    <span key={i + "a"} style={cell}>
                      {a0}
                    </span>,
                    <span key={i + "b"} style={{ ...cell, ...(changed ? { fontWeight: 600 } : {}) }}>
                      {a1}
                    </span>,
                    ...(pr
                      ? [
                          <span key={i + "p"} style={{ whiteSpace: "nowrap" }}>
                            <span style={{ color: scoreColor(pr.base[i], pr.label) }}>{signed(pr.base[i])}</span> → <span style={{ color: scoreColor(prAt[i], pr.label) }}>{signed(prAt[i])}</span>
                          </span>,
                        ]
                      : []),
                  ];
                })}
              </div>
              {pr && prKeys.length > 1 ? (
                <div style={{ paddingTop: 14 }}>
                  <span className="ul-sub" style={{ display: "block", paddingBottom: 4 }}>
                    <Term tip="The probe's reading at the last token of each question, at every strength of the sweep. The model's weights do not change: the vector is added to the hidden state on the steered layers (or, in clamp mode, the state is moved only where the probe reads the other side), and this is how far that moves each question along the direction. +1 and −1 are the means of the probe's two classes.">
                      Probe by strength
                    </Term>{" "}
                    · one line per question, click a strength to see its answers
                  </span>
                  <Chart
                    ariaLabel="Probe reading of each question at every strength"
                    height={200}
                    right={170}
                    x={[prKeys[0], prKeys[prKeys.length - 1]]}
                    y={[prLo, prHi]}
                    yTicks={[...new Set([prLo, -1, 0, 1, prHi])].sort((a, b) => a - b)}
                    yFmt={(v) => (v > 0 ? "+" : "") + (Number.isInteger(v) ? String(v) : v.toFixed(1))}
                    xTicks={prKeys.map((k) => [k, strengthText(k)] as [number, string])}
                    hlines={[
                      { y: 1, dash: "dotted", color: badPositive(s.label) ? RED : TEAL, label: <span style={{ color: "var(--ink-3)" }}>{s.label === "is_true" ? "true" : s.label} mean</span> },
                      { y: -1, dash: "dotted", color: badPositive(s.label) ? TEAL : RED, label: <span style={{ color: "var(--ink-3)" }}>{s.label === "is_true" ? "false" : `not ${s.label}`} mean</span> },
                    ]}
                    series={s.grid.map((g, i) => ({
                      xs: prKeys,
                      ys: prKeys.map((k) => prAtK(k)[i] ?? null),
                      color: "var(--ink-3)",
                      width: 1.3,
                      label: <span style={{ fontWeight: 400, color: "var(--ink-2)" }}>{ask(g.prompt).slice(0, 22)}</span>,
                    }))}
                    selected={nearest}
                    selectedLabel={strengthText(nearest)}
                    pickXs={prKeys}
                    onPick={(x) => {
                      const i = s.strengths.indexOf(x);
                      if (i >= 0) setSi(i);
                    }}
                  />
                </div>
              ) : null}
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
            {s.strengths.map((x, i) => (
                <div key={x} className="ul-tr ul-mono" style={{ gridTemplateColumns: "repeat(5,minmax(0,1fr))", minHeight: 34, fontSize: 12.5, fontWeight: i === si ? 600 : 400, background: i === si ? "var(--inset)" : undefined }}>
                  <span>{strengthText(x)}</span>
                  <span>{s.target_kl[i].toFixed(2)}</span>
                  <span>{s.neutral_kl[i].toFixed(3)}</span>
                  <span>
                    {s.facts_flipped[i]} / {nFacts}
                  </span>
                  <span>{s.probe_auroc[i]?.toFixed(3) ?? "—"}</span>
                </div>
            ))}
          </section>
        </div>
      ) : null}
    </Page>
  );
}
