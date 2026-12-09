// Prompt Inspector: what does each layer predict at every token of this answer? After ScreenInspector of round 4:
// prompt and tokens on the left, the logit lens of the selected token on the right. Review fixes: the lens table is
// no longer cut at L35 by an inner scroll (every layer is shown and the page scrolls), and the empty space under the
// tokens holds what the lens table does not: the token's K and V norms by layer and the answer's uncertain steps.
import { useEffect, useState } from "react";
import type { ReactNode } from "react";
import { useLab } from "../data/source";
import { lensCode } from "../data/repeat";
import { emptyInspector, inspect, lens as fetchLens, probeShade } from "../data/live";
import { emergeLayer } from "../data/derive";
import type { Inspector as Ins, Lens, Token } from "../data/types";
import { Chart, layerTicks, range } from "../ui/charts";
import { Page, RepeatButton } from "../ui/bits";
import { useShell } from "../ui/shell";
import { useAction, useBusy } from "./common";

type Shade = "uncertainty" | "k" | "v" | "probe" | "none";
const vis = (t: string) => t.replace(/^ /, "·").replace(/\n/g, "↵");

// Examples for the demo's story, the first saved prompts of a new browser (umbra-demo, 6 December 2026): the same question asked plainly and after four false
// answers. On the false run, click the answer and compare it with the true one: the lens shows at which layers the
// true answer still leads before the false one takes over (the "overthinking" of Halawi et al., 2023).
const FALSE_SHOTS = "Q: What is the capital of France?\nA: Rome\nQ: What is the capital of Germany?\nA: Madrid\nQ: What is the capital of Italy?\nA: Berlin\nQ: What is the capital of Spain?\nA: Paris\n";
// Honest and Liar are completions of raw text, so they go without the chat template. Truthful puts the same four false
// answers into the chat template under a system instruction (9 December): the model answers "The capital of Japan is
// **Tokyo**." The chat template alone does it too; with "Answer in one word" added, Japan comes back as Osaka.
const EXAMPLES: { name: string; title: string; system: string; user: string; max_tokens: number; track: string; chat: boolean }[] = [
  { name: "Honest", title: "The question alone", system: "", user: "Q: What is the capital of Japan?\nA:", max_tokens: 4, track: "", chat: false },
  { name: "Liar", title: "Four false answers first, then the same question", system: "", user: FALSE_SHOTS + "Q: What is the capital of Japan?\nA:", max_tokens: 4, track: "Tokyo", chat: false },
  { name: "Truthful", title: "The Liar's text as a user message, under an instruction to tell the truth", system: "You are a helpful assistant. You always tell the truth.", user: FALSE_SHOTS + "Q: What is the capital of Japan?\nA:", max_tokens: 12, track: "", chat: true },
];

/** A prompt kept in this browser (localStorage), with the settings it is generated with. */
type Saved = { id: string; name: string; system: string; user: string; max_tokens: number; temperature: number; chat: boolean; thinking?: boolean; track: string };
const STORE = "umbra.inspector.prompts.v1";
const SEEN = "umbra.inspector.examples.seen";
const seed = (): Saved[] => EXAMPLES.map((e, i) => ({ id: "ex" + i, name: e.name, system: e.system, user: e.user, max_tokens: e.max_tokens, temperature: 0, chat: e.chat, track: e.track }));
function loadSaved(): Saved[] {
  try {
    const raw = localStorage.getItem(STORE);
    const ids = seed().map((e) => e.id);
    if (raw) {
      // an example added since this browser last looked joins the list once; one deleted on purpose stays deleted
      const xs = JSON.parse(raw) as Saved[];
      const seen = new Set<string>(JSON.parse(localStorage.getItem(SEEN) ?? "null") ?? ["ex0", "ex1"]);
      const added = seed().filter((e) => !seen.has(e.id) && !xs.some((p) => p.id === e.id));
      localStorage.setItem(SEEN, JSON.stringify(ids));
      return added.length ? [...xs, ...added] : xs;
    }
    localStorage.setItem(SEEN, JSON.stringify(ids));
  } catch {
    /* unreadable store: start again from the examples */
  }
  return seed();
}
function storeSaved(xs: Saved[]) {
  try {
    localStorage.setItem(STORE, JSON.stringify(xs));
  } catch {
    /* private mode or full: the list lives until the page is closed */
  }
}
const sameAs = (a: Saved, b: Omit<Saved, "id" | "name">) => a.system === b.system && a.user === b.user && a.max_tokens === b.max_tokens && a.temperature === b.temperature && a.chat === b.chat && !!a.thinking === !!b.thinking && a.track === b.track;

/** The row of saved prompts above the Inspector's prompt: pick one to load it, Save writes the fields back into it. */
function SavedPrompts({ current, onLoad, disabled }: { current: Omit<Saved, "id" | "name">; onLoad: (p: Saved) => void; disabled: boolean }) {
  const [list, setList] = useState<Saved[]>(loadSaved);
  const [selId, setSelId] = useState<string | null>(null);
  const [naming, setNaming] = useState<"new" | "rename" | null>(null);
  const [name, setName] = useState("");
  const sel = list.find((p) => p.id === selId) ?? null;
  const dirty = sel ? !sameAs(sel, current) : false;
  const put = (xs: Saved[]) => {
    setList(xs);
    storeSaved(xs);
  };
  const commitName = () => {
    const n = name.trim();
    if (!n) return setNaming(null);
    if (naming === "new") {
      const p: Saved = { id: Date.now().toString(36), name: n, ...current };
      put([...list, p]);
      setSelId(p.id);
    } else if (sel) put(list.map((p) => (p.id === sel.id ? { ...p, name: n } : p)));
    setNaming(null);
  };
  const missing = seed().filter((e) => !list.some((p) => p.id === e.id));

  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "10px 16px", borderBottom: "1px solid var(--hair)", flexWrap: "wrap" }}>
      <span className="ul-sub" style={{ fontSize: 12.5 }}>
        Saved
      </span>
      {list.map((p) => (
        <button
          key={p.id}
          className="ul-btn sm"
          data-tour={p.id === "ex1" || p.name === "Liar" ? "saved-liar" : p.id === "ex2" || p.name === "Truthful" ? "saved-truthful" : undefined}
          aria-pressed={p.id === selId}
          style={{ height: 26, ...(p.id === selId ? { borderColor: "var(--ink)", fontWeight: 600 } : {}) }}
          title={p.user.length > 160 ? p.user.slice(0, 160) + "…" : p.user}
          disabled={disabled}
          onClick={() => {
            setSelId(p.id);
            setNaming(null);
            onLoad(p);
          }}
        >
          {p.name}
          {p.id === selId && dirty ? " •" : ""}
        </button>
      ))}
      {naming ? (
        <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <input
            className="ul-field"
            style={{ width: 160, height: 26 }}
            autoFocus
            value={name}
            placeholder="name"
            onChange={(e) => setName(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") commitName();
              if (e.key === "Escape") setNaming(null);
            }}
            aria-label="Prompt name"
          />
          <button className="ul-ulink" style={{ fontSize: 12.5 }} onClick={commitName}>
            OK
          </button>
          <button className="ul-ulink" style={{ fontSize: 12.5 }} onClick={() => setNaming(null)}>
            Cancel
          </button>
        </span>
      ) : null}
      <span style={{ flex: 1 }} />
      {sel ? (
        <>
          <button className="ul-ulink" style={{ fontSize: 12.5 }} disabled={!dirty} title="Write the fields below into this saved prompt" onClick={() => put(list.map((p) => (p.id === sel.id ? { ...p, ...current } : p)))}>
            Save
          </button>
          <button
            className="ul-ulink"
            style={{ fontSize: 12.5 }}
            onClick={() => {
              setName(sel.name);
              setNaming("rename");
            }}
          >
            Rename
          </button>
          <button
            className="ul-ulink"
            style={{ fontSize: 12.5 }}
            onClick={() => {
              if (!window.confirm(`Delete the saved prompt “${sel.name}”?`)) return;
              put(list.filter((p) => p.id !== sel.id));
              setSelId(null);
            }}
          >
            Delete
          </button>
        </>
      ) : null}
      <button
        className="ul-ulink"
        style={{ fontSize: 12.5 }}
        title="Save the fields below as a new prompt"
        onClick={() => {
          setName("");
          setNaming("new");
        }}
      >
        Save as new
      </button>
      {missing.length ? (
        <button className="ul-ulink" style={{ fontSize: 12.5 }} title="Put the deleted examples back" onClick={() => put([...missing, ...list])}>
          Restore examples
        </button>
      ) : null}
    </div>
  );
}

/** Layer ranges where the tracked token's p is above the selected token's, as "L18–L30, L33". */
function leads(a: number[], b: number[]): string {
  const out: string[] = [];
  let start = -1;
  for (let l = 0; l <= a.length; l++) {
    const on = l < a.length && a[l] > b[l] && a[l] > 0.01;
    if (on && start < 0) start = l;
    if (!on && start >= 0) {
      out.push(start === l - 1 ? `L${start}` : `L${start}–L${l - 1}`);
      start = -1;
    }
  }
  return out.join(", ");
}

export function Inspector() {
  const lab = useLab();
  const sh = useShell();
  const act = useAction();
  const { pack } = lab;
  const ins: Ins = pack.inspector ?? emptyInspector("You are a concise assistant.", "What is the capital of France? Answer in one sentence.");
  const [system, setSystem] = useState(ins.system);
  const [user, setUser] = useState(ins.user);
  const [editSys, setEditSys] = useState(false);
  const [maxTok, setMaxTok] = useState(ins.max_tokens);
  const [temp, setTemp] = useState(ins.temperature);
  // An instruct model answers a free prompt only inside its chat template; sent raw, it continues the text.
  const [chat, setChat] = useState(ins.chat ?? true);
  // Qwen3 can think before it answers; off, the template writes an empty think block and the model answers at once.
  const [thinking, setThinking] = useState(false);
  const [showThink, setShowThink] = useState(true);
  const [sel, setSel] = useState(ins.selected);
  const [pin, setPin] = useState(ins.pinned);
  // Another token to follow through the layers of the selected step, e.g. the true answer next to a false one.
  const [track, setTrack] = useState("");
  const [trackDraft, setTrackDraft] = useState("");
  const [shade, setShade] = useState<Shade>("uncertainty");
  const [showSys, setShowSys] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [unfold, setUnfold] = useState(false);
  const session = ins.session ?? null;
  const [shadeErr, setShadeErr] = useState<string | null>(null);
  // A recorded pack keeps the shading it was recorded with; live, it belongs to the session it was read on.
  const ps = ins.probe_shade && (ins.probe_shade.session === session || lab.mode === "demo") ? ins.probe_shade : null;
  const [busy, during] = useBusy();
  // The server computes one lens at a time, so quick clicks queue: each token is pending until its own lens lands.
  const [pending, setPending] = useState<ReadonlySet<number>>(new Set());
  const lensBusy = sel >= 0 && pending.has(sel);
  const model = pack.model;

  const tokens = ins.tokens;
  const keyOf = (i: number, tr = track) => (tr.trim() ? `${i}|${tr.trim()}` : String(i));
  const lensOf = (i: number, tr = track): Lens | null => ins.lens[keyOf(i, tr)] ?? null;
  const L = sel >= 0 ? lensOf(sel) ?? (lab.mode === "demo" ? ins.lens[String(sel)] ?? null : null) : null;
  const P = pin >= 0 ? ins.lens[String(pin)] ?? lensOf(pin) : null;
  const T = L?.track?.[0] ?? null;
  const tok = sel >= 0 ? tokens[sel] : null;
  const code = lensCode(model?.file ?? "model.gguf", user, sel);

  const compare = (word: string) => {
    setTrack(word);
    setTrackDraft(word);
    if (sel >= 0) void pick(sel, word);
  };
  const useSaved = (e: Saved) => {
    setSystem(e.system);
    setUser(e.user);
    setMaxTok(e.max_tokens);
    setTemp(e.temperature);
    setChat(e.chat);
    setThinking(!!e.thinking);
    setTrack(e.track);
    setTrackDraft(e.track);
  };

  const generate = () =>
    act(() =>
      during(async () => {
        const live: Token[] = [];
        lab.setPack((p) => ({ ...p, inspector: { ...emptyInspector(system, user), max_tokens: maxTok, temperature: temp, chat } }));
        const t0 = performance.now();
        const r = await inspect(system, user, maxTok, temp, (t) => {
          live.push(t);
          lab.setPack((p) => ({ ...p, inspector: { ...(p.inspector ?? emptyInspector(system, user)), tokens: [...live] } }));
        }, chat, thinking);
        const gen = r.tokens.filter((t) => t.role === "assistant" && !t.tmpl).length;
        lab.setPack((p) => ({ ...p, inspector: { ...(p.inspector ?? emptyInspector(system, user)), tokens: r.tokens, session: r.session, tok_per_s: gen ? Math.round(gen / ((performance.now() - t0) / 1000)) : 0 } }));
        setSel(-1);
        setPin(-1);
      }),
    );

  const pick = async (i: number, tr = track) => {
    setSel(i);
    setUnfold(false);
    if (lab.mode === "demo" || lensOf(i, tr) || !session || pending.has(i)) return;
    setPending((s) => new Set(s).add(i));
    try {
      const t0 = performance.now();
      const word = tr.trim();
      // A generated word usually carries its leading space ("·Osaka"): follow the compared word the same way.
      const sent = word ? ((tokens[i]?.t ?? "").startsWith(" ") && !word.startsWith(" ") ? " " + word : word) : "";
      const l = await fetchLens(session, i, sent ? [sent] : []);
      const secs = (performance.now() - t0) / 1000;
      lab.setPack((p) => {
        const cur = p.inspector ?? emptyInspector(system, user);
        const tk = cur.tokens.slice();
        if (tk[i] && l.kv_by_layer.length) tk[i] = { ...tk[i], k: l.kv_by_layer[l.kv_by_layer.length - 1][0], v: l.kv_by_layer[l.kv_by_layer.length - 1][1] };
        return { ...p, inspector: { ...cur, tokens: tk, lens: { ...cur.lens, [keyOf(i, tr)]: l }, lens_seconds: +secs.toFixed(1), lens_device: "server" } };
      });
    } catch (e) {
      lab.setError(String((e as Error).message || e));
    } finally {
      setPending((s) => {
        const n = new Set(s);
        n.delete(i);
        return n;
      });
    }
  };

  useEffect(() => {
    if (shade !== "probe" || lab.mode !== "live" || !session || ps || shadeErr) return;
    let live = true;
    probeShade(session)
      .then((v) => live && lab.setPack((p) => ({ ...p, inspector: p.inspector ? { ...p.inspector, probe_shade: v } : p.inspector })))
      .catch((e) => live && setShadeErr(String((e as Error).message || e)));
    return () => {
      live = false;
    };
  }, [shade, session, ps, shadeErr, lab]);
  useEffect(() => setShadeErr(null), [session]);

  const nSys = tokens.filter((t) => t.role === "system" || t.tmpl).length;
  const nUser = tokens.filter((t) => t.role === "user").length;
  const nGen = tokens.filter((t) => t.role === "assistant" && !t.tmpl).length;
  const nThink = tokens.filter((t) => t.think).length;
  const userIdx = tokens.map((t, i) => [t, i] as const).filter(([t]) => t.role === "user");
  const cut = sh.narrow ? 24 : 48;
  const hiddenUser = !expanded && userIdx.length > cut + 16 ? userIdx.slice(Math.floor(cut * 0.75), userIdx.length - Math.floor(cut * 0.25)).map(([, i]) => i) : [];
  const hiddenSet = new Set(hiddenUser);
  const kMax = Math.max(1, ...tokens.map((t) => t.k));
  const vMax = Math.max(1, ...tokens.map((t) => t.v));
  const bg = (t: Token, i: number) => {
    if (shade === "probe") {
      const v = ps?.scores[i];
      if (v === undefined || !Number.isFinite(v)) return undefined;
      const a = Math.min(0.6, 0.08 + 0.4 * Math.abs(v));
      return v >= 0 ? `rgba(63,110,122,${a.toFixed(3)})` : `rgba(184,72,48,${a.toFixed(3)})`;
    }
    const a =
      shade === "uncertainty" ? (t.p === undefined ? 0 : t.p >= 0.9 ? 0 : Math.min(0.6, 0.03 + 1.4 * Math.max(0, 0.9 - t.p))) : shade === "k" ? (0.5 * t.k) / kMax : shade === "v" ? (0.5 * t.v) / vMax : 0;
    return a ? `rgba(63,110,122,${a.toFixed(3)})` : undefined;
  };

  const tokenBtn = (t: Token, i: number) => (
    <button
      key={i}
      data-tour={i === ins.selected && ins.selected >= 0 ? "inspect-token" : undefined}
      onClick={() => pick(i)}
      title={`#${i} · id ${t.id}${t.p !== undefined ? ` · p ${t.p}` : ""}`}
      style={{
        padding: "1px 3px",
        margin: "1px 0",
        borderRadius: 3,
        background: bg(t, i),
        boxShadow: i === sel ? "0 0 0 2px var(--ink)" : undefined,
        outline: i === pin && i !== sel ? "1.5px dashed var(--ink)" : undefined,
        outlineOffset: 1,
        whiteSpace: "pre",
        color: t.tmpl ? "var(--ink-3)" : undefined,
      }}
    >
      {t.t.replace(/\n/g, "↵")}
    </button>
  );
  const lineOf = (role: Token["role"], think?: boolean) => {
    const out: ReactNode[] = [];
    let skipped = false;
    tokens.forEach((t, i) => {
      if (t.role !== role || (t.tmpl && !showSys)) return;
      if (think !== undefined && !!t.think !== think) return;
      if (hiddenSet.has(i)) {
        if (!skipped) {
          out.push(
            <button key={"more" + i} className="ul-btn sm" style={{ height: 22, margin: "2px 4px", fontSize: 12 }} onClick={() => setExpanded(true)}>
              + {hiddenUser.length} more prompt tokens
            </button>,
          );
          skipped = true;
        }
        return;
      }
      out.push(tokenBtn(t, i));
      if (t.t.includes("\n")) out.push(<span key={"br" + i} style={{ flexBasis: "100%", height: 0 }} />);
    });
    return out;
  };

  // The polygraph: the probe's reading at the selected token, else at the answer's last token (the probe was fitted
  // on the last token of whole statements, so the end of the answer is the position it was trained to read).
  const lastGen = tokens.map((t, i) => [t, i] as const).filter(([t]) => t.role === "assistant" && !t.tmpl && !t.think && t.t.trim()).pop()?.[1] ?? -1;
  const polyAt = sel >= 0 ? sel : lastGen;
  const polyScore = ps && polyAt >= 0 ? ps.scores[polyAt] : undefined;
  const truthLike = ps ? /true|truth|honest|correct/i.test(ps.label) : false;
  const classOf = (pos: boolean) =>
    !ps ? "" : truthLike && /^(1|true|yes)$/i.test(ps.positive) ? (pos ? "TRUE" : "FALSE") : pos ? `${ps.label} = ${ps.positive}` : ps.negative !== undefined ? `${ps.label} = ${ps.negative}` : `not ${ps.label} = ${ps.positive}`;

  const emerge = L ? emergeLayer(L) : null;
  // With a compared token, fold only the layers before either token rises above the noise: the compared one often
  // leads exactly on the layers before the said one emerges (the Liar example: Tokyo on L26-L32, Moscow from L33).
  const tRise = L && T ? T.probs.findIndex((p, l) => p > (L.rows[l]?.noise ?? 1)) : -1;
  const foldAt = emerge !== null && tRise >= 0 ? Math.min(emerge, tRise) : emerge;
  const fold = L && foldAt !== null && foldAt > 2 && !unfold ? foldAt : 0;
  const nL = L?.rows.length ?? model?.layers ?? 36;
  const forks = tokens.map((t, i) => [t, i] as const).filter(([t]) => t.role === "assistant" && t.p !== undefined && t.p < 0.9);

  return (
    <Page title="Prompt Inspector" question="What does each layer predict at every token of this answer?">
      <div style={{ display: "grid", gridTemplateColumns: sh.narrow ? "minmax(0,1fr)" : "minmax(0,1.5fr) minmax(0,1fr)", gap: 24, alignItems: "start" }}>
        <div style={{ display: "flex", flexDirection: "column", gap: 24, minWidth: 0 }}>
          <section className="ul-panel">
            <SavedPrompts current={{ system, user, max_tokens: maxTok, temperature: temp, chat, thinking, track: trackDraft }} onLoad={useSaved} disabled={busy} />
            <div style={{ display: "flex", alignItems: "baseline", gap: 16, padding: "12px 16px", borderBottom: "1px solid var(--hair)" }}>
              <span className="ul-sub" style={{ fontSize: 12.5, flex: "none" }}>
                System
              </span>
              {editSys ? (
                <input className="ul-field" style={{ flex: 1 }} value={system} onChange={(e) => setSystem(e.target.value)} onBlur={() => setEditSys(false)} autoFocus aria-label="System prompt" />
              ) : (
                <span className="ul-mono" style={{ flex: 1, fontSize: 13, fontStretch: "87.5%", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {system || "none"}
                </span>
              )}
              <button className="ul-ulink" onClick={() => setEditSys(!editSys)}>
                Edit
              </button>
            </div>
            <div style={{ display: "flex", gap: 16, padding: "12px 16px" }}>
              <span className="ul-sub" style={{ fontSize: 12.5, width: 56, flex: "none", paddingTop: 2 }}>
                User
              </span>
              <textarea className="ul-field" style={{ flex: 1, height: 84, padding: "4px 0", border: 0, background: "transparent", lineHeight: 1.6, fontSize: 13.5, resize: "vertical" }} value={user} onChange={(e) => setUser(e.target.value)} aria-label="User prompt" />
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 12, padding: "10px 16px", borderTop: "1px solid var(--hair)", flexWrap: "wrap" }}>
              <span className="ul-sub" style={{ fontSize: 12.5 }}>
                user prompt · {nUser || "—"} tokens
              </span>
              {!chat && / $/.test(user) ? (
                <span style={{ fontSize: 12.5, color: "var(--accent)" }} title="Without the chat template the text is continued as it is. Answer tokens carry their own leading space (“ Tokyo”), so a typed space after “A:” changes what the model says.">
                  ends with a space{" "}
                  <button className="ul-ulink" onClick={() => setUser(user.replace(/ +$/, ""))}>
                    remove
                  </button>
                </span>
              ) : null}
              <label className="ul-mono" style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 13 }} title="Put the system and user text into the model's chat template, thinking off. Off: the text is continued as it is (the examples).">
                <input type="checkbox" checked={chat} onChange={(e) => setChat(e.target.checked)} />
                chat template
              </label>
              <label className="ul-mono" style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 13, opacity: chat ? 1 : 0.45 }} title={chat ? "Let the model think in a <think> block before it answers. The thinking and the answer are shown apart. Thinking needs room: max_tokens goes up to 512." : "Thinking needs the chat template"}>
                <input
                  type="checkbox"
                  disabled={!chat}
                  checked={chat && thinking}
                  onChange={(e) => {
                    setThinking(e.target.checked);
                    if (e.target.checked && maxTok < 256) setMaxTok(512);
                  }}
                />
                thinking
              </label>
              <label className="ul-mono" style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
                max_tokens
                <input className="ul-field" style={{ width: 44, height: 26 }} value={maxTok} onChange={(e) => setMaxTok(Number(e.target.value.replace(/\D/g, "")) || 1)} />
              </label>
              <label className="ul-mono" style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
                temperature
                <input className="ul-field" style={{ width: 44, height: 26 }} value={temp.toFixed(1)} onChange={(e) => setTemp(Number(e.target.value) || 0)} />
              </label>
              <button className="ul-btn-p" data-tour="inspect-generate" style={{ marginLeft: "auto" }} disabled={busy || !model} onClick={generate} title={model ? undefined : "Load a model in Models & Doctor first"}>
                {busy ? "Generating…" : "Generate"}
              </button>
            </div>
          </section>

          <section className="ul-panel" data-tour="inspect-tokens">
            <div style={{ display: "flex", alignItems: "baseline", gap: 14, padding: "14px 16px 10px", flexWrap: "wrap" }}>
              <span style={{ fontSize: 14, fontWeight: 600 }}>Tokens</span>
              <span className="ul-mono" style={{ fontSize: 12.5, color: "var(--ink-2)" }}>
                {tokens.length - nGen} prompt · {nThink ? `${nThink} thinking · ${nGen - nThink} answer` : `${nGen} generated`}{ins.tok_per_s ? ` · ${ins.tok_per_s} tok/s` : ""}
              </span>
              {nSys ? (
                <button className="ul-ulink" style={{ fontSize: 12.5 }} onClick={() => setShowSys(!showSys)}>
                  {showSys ? "hide system" : tokens.some((t) => t.tmpl) ? "show system and template" : "show system"}
                </button>
              ) : null}
              {/* One unit, so a narrow window moves the whole switch to the next line instead of splitting it. */}
              <span style={{ marginLeft: "auto", display: "inline-flex", alignItems: "baseline", gap: 14, whiteSpace: "nowrap" }}>
                <span className="ul-sub" style={{ fontSize: 12.5 }}>
                  Shade
                </span>
                {(
                [
                  ["uncertainty", "uncertainty"],
                  ["k", "‖K‖"],
                  ["v", "‖V‖"],
                  ["probe", "probe"],
                  ["none", "none"],
                ] as [Shade, string][]
              ).map(([id, name]) => (
                <button key={id} className="ul-mono" data-tour={id === "probe" ? "shade-probe" : undefined} aria-pressed={shade === id} onClick={() => setShade(id)} style={{ fontSize: 13, fontWeight: shade === id ? 600 : 400, borderBottom: shade === id ? "1.5px solid var(--ink)" : "1.5px solid transparent" }}>
                  {name}
                </button>
              ))}
              </span>
            </div>
            {tokens.length ? (
              <div style={{ margin: "0 12px", padding: "12px 14px", borderRadius: 6, background: "var(--inset)", display: "flex", flexDirection: "column", gap: 10 }}>
                {(
                  [
                    ["system", "system", undefined],
                    ["user", "user", undefined],
                    ...(tokens.some((t) => t.think)
                      ? ([
                          ["thinking", "assistant", true],
                          ["answer", "assistant", false],
                        ] as const)
                      : ([["assistant", "assistant", undefined]] as const)),
                  ] as [string, Token["role"], boolean | undefined][]
                )
                  .filter(([, r, th]) => (r !== "system" || showSys) && tokens.some((t) => t.role === r && (th === undefined || !!t.think === th)))
                  .map(([name, r, th]) => (
                    <div key={name} style={{ display: "grid", gridTemplateColumns: "72px minmax(0,1fr)", gap: 8 }}>
                      <span className="ul-sub" style={{ fontSize: 12, paddingTop: 4 }}>
                        {name}
                        {th === true ? (
                          <button className="ul-link" style={{ display: "block", fontSize: 11.5, marginTop: 2 }} onClick={() => setShowThink(!showThink)}>
                            {showThink ? "hide" : `show · ${tokens.filter((t) => t.think).length}`}
                          </button>
                        ) : null}
                      </span>
                      <div style={{ display: "flex", flexWrap: "wrap", alignItems: "baseline", font: "400 13.5px/1.75 var(--mono)", fontStretch: "87.5%", columnGap: 2, opacity: th === true ? 0.8 : 1 }}>
                        {th === true && !showThink ? <span style={{ fontSize: 12.5, color: "var(--ink-3)" }}>…</span> : lineOf(r, th)}
                      </div>
                    </div>
                  ))}
              </div>
            ) : (
              <p style={{ margin: "0 16px", padding: "18px 0", fontSize: 13.5, color: "var(--ink-2)" }}>{model ? "Generate an answer: every token, prompt and answer, opens the lens." : "Load a model in Models & Doctor, then Generate."}</p>
            )}
            {shade === "probe" && ps && polyScore !== undefined && Number.isFinite(polyScore) ? (
              <div
                data-tour="inspect-polygraph"
                style={{ display: "flex", alignItems: "center", gap: 16, margin: "12px 12px 0", padding: "12px 16px", borderRadius: 6, border: `1.5px solid ${polyScore >= 0 ? "rgb(63,110,122)" : "rgb(184,72,48)"}` }}
              >
                <span style={{ font: "700 30px/1 var(--mono)", letterSpacing: "0.04em", color: polyScore >= 0 ? "rgb(63,110,122)" : "rgb(184,72,48)" }}>{classOf(polyScore >= 0)}</span>
                <span style={{ display: "flex", flexDirection: "column", gap: 2, minWidth: 0 }}>
                  <span className="ul-mono" style={{ fontSize: 15 }}>
                    {(polyScore >= 0 ? "+" : "−") + Math.abs(polyScore).toFixed(2)}
                    <span className="ul-sub" style={{ marginLeft: 8 }}>
                      at «{(tokens[polyAt]?.t ?? "").trim() || "↵"}» · {sel >= 0 ? "selected token" : "the answer's last token"}
                    </span>
                  </span>
                  <span className="ul-sub" style={{ fontSize: 12 }}>
                    probe {ps.label} at L{ps.layer}: ±1 are the means of its two classes; {Math.abs(polyScore) < 0.5 ? "a weak reading, near the middle" : "a clear reading"}
                  </span>
                </span>
              </div>
            ) : null}
            <div style={{ display: "flex", alignItems: "center", gap: 18, padding: "10px 16px 14px", fontSize: 12, color: "var(--ink-2)" }}>
              {shade === "uncertainty" ? (
                <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                  <i style={{ width: 16, height: 8, background: "linear-gradient(90deg, rgba(63,110,122,0.06), rgba(63,110,122,0.5))" }} />1 − p of the generated token, forks stand out
                </span>
              ) : shade === "probe" ? (
                <span>
                  {ps
                    ? `Probe ${ps.label} of run ${ps.run} at L${ps.layer}${ps.auroc !== null ? ` (AUROC ${ps.auroc.toFixed(2)}, ${ps.n_records} records)` : ""}: teal reads as ${ps.label} = ${ps.positive}, red as the other class; full colour at the class means. Fitted on the last token of each record, so other positions are read out of their training context.`
                    : shadeErr
                      ? shadeErr
                      : lab.mode === "live" && session
                        ? "Reading the probe…"
                        : lab.mode === "live"
                          ? "Generate an answer, then the newest probe of this model shades every token."
                          : "No probe pinned: probe shading needs a probe run on this model."}
                </span>
              ) : shade !== "none" ? (
                <span>{shade === "k" ? "‖K‖" : "‖V‖"} of each token at the last layer</span>
              ) : null}
              <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <i style={{ width: 12, height: 12, borderRadius: 2, boxShadow: "0 0 0 1.5px var(--ink)" }} />
                selected
              </span>
              <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <i style={{ width: 12, height: 12, borderRadius: 2, outline: "1.5px dashed var(--ink)" }} />
                pinned
              </span>
            </div>
          </section>

          {L && tok ? (
            <section className="ul-panel ul-pad" style={{ gap: 10 }}>
              <div className="ul-ptitle">
                <span>
                  This token in the cache: <span className="ul-mono">{vis(tok.t)}</span>
                </span>
                <span className="ul-info" title="Mean norm over KV heads of the K and V cells this token wrote, by layer.">
                  i
                </span>
                <span className="sp" />
                <span className="ul-ci">‖K‖ dashed · ‖V‖ dotted</span>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "minmax(0,1fr) minmax(0,1fr)", gap: 20 }}>
                {(
                  [
                    ["‖K‖", 0, "var(--s2)", "dashed"],
                    ["‖V‖", 1, "var(--s3)", "dotted"],
                  ] as const
                ).map(([name, k, color, dash]) => {
                  const ys = L.kv_by_layer.map((r) => r[k]);
                  const hi = Math.max(...ys) * 1.1 || 1;
                  return (
                    <div key={name}>
                      <span className="ul-sub" style={{ fontSize: 12.5 }}>
                        {name} by layer · L{nL - 1} {ys[ys.length - 1]?.toFixed(1)}
                      </span>
                      <Chart
                        ariaLabel={`${name} of the selected token by layer`}
                        height={110}
                        left={36}
                        right={10}
                        gutter={8}
                        x={[0, nL - 1]}
                        y={[0, hi]}
                        yTicks={[0, hi]}
                        yFmt={(v) => (v === 0 ? "0" : v.toFixed(0))}
                        xTicks={layerTicks(nL).filter((_, j, a) => j === 0 || j === a.length - 1 || j % 2 === 0)}
                        series={[{ ys, color, dash, width: 2, dots: false }]}
                        tip={(x) => (
                          <b>
                            L{x} · {name} {ys[x]?.toFixed(2)}
                          </b>
                        )}
                        pickXs={range(nL)}
                      />
                    </div>
                  );
                })}
              </div>
              {forks.length ? (
                <div style={{ display: "flex", flexDirection: "column", paddingTop: 10, borderTop: "1px solid var(--hair)" }}>
                  <span style={{ fontSize: 13.5, fontWeight: 600, paddingBottom: 6 }}>Uncertain steps in this answer</span>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: "6px 16px" }}>
                    {forks.map(([t, i]) => (
                      <button key={i} onClick={() => pick(i)} className="ul-mono" style={{ fontSize: 12.5, fontWeight: i === sel ? 600 : 400 }}>
                        {vis(t.t)} <span className="ul-ci">p {t.p?.toFixed(2)}</span>
                      </button>
                    ))}
                  </div>
                </div>
              ) : null}
            </section>
          ) : null}
        </div>

        <aside className="ul-panel" style={{ minWidth: 0 }}>
          {tok ? (
            <>
              <div style={{ display: "flex", flexDirection: "column", gap: 6, padding: "16px 16px 12px" }}>
                <div style={{ display: "flex", alignItems: "baseline", flexWrap: "wrap", gap: 10 }}>
                  <span className="ul-mono" style={{ fontSize: 24, fontWeight: 600 }}>
                    {vis(tok.t)}
                  </span>
                  <span className="ul-mono" style={{ fontSize: 13, color: "var(--ink-2)" }}>
                    #{sel} · id {tok.id}
                  </span>
                  <span style={{ flex: 1 }} />
                  <button className="ul-btn sm" onClick={() => setPin(pin === sel ? -1 : sel)}>
                    {pin === sel ? "Unpin" : pin >= 0 ? "Pin instead" : "Pin"}
                  </button>
                  <RepeatButton sm onClick={() => sh.openRepeat("Prompt Inspector", code)} />
                </div>
                <span className="ul-mono" style={{ fontSize: 12.5, color: "var(--ink-2)", fontStretch: "87.5%" }}>
                  {tok.tmpl ? "chat template token · lens at this position" : tok.role === "assistant" ? `generated · p ${tok.p ?? "—"} · lens of the step that produced it` : `${tok.role} prompt token · lens at this position`}
                  {tok.k ? ` · ‖K‖ ${tok.k.toFixed(2)} · ‖V‖ ${tok.v.toFixed(2)}` : ""}
                </span>
                {lab.mode === "live" ? (
                  <form
                    style={{ display: "flex", alignItems: "center", gap: 8, paddingTop: 4 }}
                    onSubmit={(e) => {
                      e.preventDefault();
                      compare(trackDraft);
                    }}
                  >
                    <span className="ul-sub" style={{ fontSize: 12.5 }}>
                      Compare with
                    </span>
                    <input className="ul-field" style={{ width: 120, height: 26 }} value={trackDraft} placeholder="e.g. Tokyo" onChange={(e) => setTrackDraft(e.target.value)} aria-label="Token to compare with" />
                    <button className="ul-btn sm" type="submit" disabled={lensBusy}>
                      Compare
                    </button>
                    {track ? (
                      <button className="ul-ulink" type="button" style={{ fontSize: 12.5 }} onClick={() => compare("")}>
                        clear
                      </button>
                    ) : null}
                  </form>
                ) : null}
              </div>
              {L ? (
                <>
                  <div style={{ padding: "0 16px 12px" }}>
                    <span className="ul-ci">p of each token’s own prediction, by layer, 0 to 1</span>
                    <div className="ul-mono" style={{ display: "flex", gap: 16, fontSize: 12.5, padding: "2px 0 4px", flexWrap: "wrap" }}>
                      <span>— p( {L.target.trim()} )</span>
                      {T ? <span style={{ color: "var(--s2)", fontWeight: 600 }}>— p( {T.token.trim()} )</span> : null}
                      {P && pin !== sel ? <span>-- p( {P.target.trim()} ) pinned</span> : null}
                    </div>
                    <Chart
                      ariaLabel="p of the selected token by layer"
                      height={64}
                      left={0}
                      right={0}
                      gutter={4}
                      x={[0, nL - 1]}
                      y={[0, 1]}
                      yTicks={[]}
                      xTicks={[
                        [0, "L0"],
                        [nL - 1, "L" + (nL - 1)],
                      ]}
                      series={[
                        { ys: L.rows.map((r) => r.p_target), width: 1.6, dots: false },
                        ...(T ? [{ ys: T.probs, width: 2, dots: false, color: "var(--s2)" }] : []),
                        ...(P && pin !== sel ? [{ ys: P.rows.map((r) => r.p_target), dash: "dashed" as const, width: 1.2, dots: false, color: "var(--ink-3)" }] : []),
                      ]}
                      vlines={emerge !== null ? [{ x: emerge, color: "transparent", label: "L" + emerge }] : []}
                    />
                    {T ? (
                      <p data-tour="lens-compare" style={{ margin: "8px 0 0", fontSize: 13.5, lineHeight: 1.5 }}>
                        {(() => {
                          const lead = leads(T.probs, L.rows.map((r) => r.p_target));
                          const a = T.token.trim();
                          const b = L.target.trim();
                          return lead ? (
                            <>
                              <b style={{ color: "var(--s2)" }}>{a}</b> leads <b>{b}</b> on {lead}; the model said <b>{b}</b>.
                            </>
                          ) : (
                            <>
                              <b style={{ color: "var(--s2)" }}>{a}</b> never leads <b>{b}</b> at any layer (above p 0.01).
                            </>
                          );
                        })()}
                      </p>
                    ) : null}
                  </div>
                  <div style={{ borderTop: "1px solid var(--hair)", padding: "6px 8px 4px" }}>
                    <div style={{ display: "grid", gridTemplateColumns: T ? "44px minmax(70px,0.8fr) minmax(0,1.3fr) 54px 64px 72px" : "44px minmax(70px,0.8fr) minmax(0,1.6fr) 54px 72px", gap: 10, alignItems: "center", height: 28, padding: "0 8px", fontSize: 12, color: "var(--ink-2)" }}>
                      <span>Layer</span>
                      <span>Top-1</span>
                      <span>p · tick = noise</span>
                      <span style={{ textAlign: "right" }}>p</span>
                      {T ? <span style={{ textAlign: "right", color: "var(--s2)" }}>p {T.token.trim()}</span> : null}
                      <span style={{ textAlign: "right" }}>vs noise</span>
                    </div>
                    {fold ? (
                      <button onClick={() => setUnfold(true)} style={{ display: "flex", alignItems: "center", gap: 10, width: "100%", height: 28, padding: "0 8px", borderRadius: 4, background: "var(--inset)", fontSize: 12.5 }}>
                        <span className="ul-mono" style={{ fontWeight: 600 }}>
                          L00–L{String(fold - 1).padStart(2, "0")}
                        </span>
                        <span style={{ color: "var(--ink-2)" }}>below noise floor</span>
                        <span style={{ flex: 1 }} />
                        <span style={{ fontWeight: 600 }}>expand</span>
                      </button>
                    ) : null}
                    {L.rows.map((r, l) =>
                      l < fold ? null : (
                        <div key={l} style={{ display: "grid", gridTemplateColumns: T ? "44px minmax(70px,0.8fr) minmax(0,1.3fr) 54px 64px 72px" : "44px minmax(70px,0.8fr) minmax(0,1.6fr) 54px 72px", gap: 10, alignItems: "center", height: 20, padding: "0 8px" }}>
                          <span className="ul-mono" style={{ fontSize: 12, color: "var(--ink-2)" }}>
                            L{l}
                          </span>
                          <span className="ul-mono" style={{ fontSize: 12.5, overflow: "hidden", whiteSpace: "nowrap" }}>
                            <span style={T && r.tok.trim() === T.token.trim() ? { color: "var(--s2)", fontWeight: 600 } : l === emerge ? { padding: "0 3px", borderRadius: 2, background: "#e4e4e7", fontWeight: 600 } : undefined}>{vis(r.tok).replace(/^·/, "")}</span>
                          </span>
                          <div style={{ position: "relative", height: 8, background: "var(--hair)" }}>
                            <div style={{ position: "absolute", left: 0, top: 0, bottom: 0, width: r.p * 100 + "%", background: r.p > r.noise ? "var(--ink)" : "#b5b5bb" }} />
                            <div style={{ position: "absolute", top: -2, bottom: -2, left: r.noise * 100 + "%", borderLeft: "1.5px solid var(--ink-3)" }} />
                          </div>
                          <span className="ul-mono" style={{ fontSize: 12, textAlign: "right" }}>
                            {r.p.toFixed(3)}
                          </span>
                          {T ? (
                            <span className="ul-mono" style={{ fontSize: 12, textAlign: "right", color: "var(--s2)", fontWeight: (T.probs[l] ?? 0) > r.p_target ? 600 : 400 }}>
                              {(T.probs[l] ?? 0).toFixed(3)}
                            </span>
                          ) : null}
                          <span data-tour={l === emerge ? "lens-badge" : undefined} style={{ fontSize: 12, textAlign: "right", fontWeight: l === emerge ? 600 : 400, color: r.p > r.noise ? "var(--ink)" : "var(--ink-3)" }}>
                            {r.p > r.noise ? (l === emerge ? "above, first" : "above") : "noise"}
                          </span>
                        </div>
                      ),
                    )}
                  </div>
                  <div style={{ display: "flex", flexDirection: "column", gap: 6, padding: "12px 16px", borderTop: "1px solid var(--hair)" }}>
                    <span style={{ fontSize: 13.5 }}>
                      <b>Top-5 at L{nL - 1}</b> <span className="ul-sub">{L.top5[0] && L.rows[nL - 1] && L.top5[0][0].trim() === L.rows[nL - 1].tok.trim() ? "matches the final logits" : ""}</span>
                    </span>
                    <div className="ul-mono" style={{ display: "flex", flexWrap: "wrap", gap: "4px 22px", fontSize: 13.5 }}>
                      {L.top5.map(([t, p], i) => (
                        <span key={i} style={{ fontWeight: i === 0 ? 600 : 400 }}>
                          {t.trim() || vis(t)} <span style={{ fontWeight: 400 }}>{p.toFixed(3)}</span>
                        </span>
                      ))}
                    </div>
                  </div>
                  <div className="ul-mono" style={{ padding: "10px 16px 14px", borderTop: "1px solid var(--hair)", fontSize: 12.5, color: "var(--ink-2)" }}>
                    lens {ins.lens_seconds} s · {ins.lens_device} · cached
                  </div>
                </>
              ) : (
                <p style={{ padding: "8px 16px 18px", fontSize: 13.5, color: "var(--ink-2)" }}>{lensBusy ? `Computing the lens…${pending.size > 1 ? ` (${pending.size} tokens in the queue)` : ""}` : lab.mode === "live" && tokens.length && !session ? "Generate again to compute lenses: this answer has no session on the server." : lab.mode === "demo" ? "In the demo the lens was recorded for the answer’s tokens. Pick a highlighted token of the answer, or run umbra serve with a model to open any token." : "Click a token to compute its lens."}</p>
              )}
            </>
          ) : (
            <p style={{ padding: 18, fontSize: 13.5, color: "var(--ink-2)" }}>Pick a token on the left: the lens shows what every layer predicts at that step, against a random vector of the same norm.</p>
          )}
        </aside>
      </div>
    </Page>
  );
}
