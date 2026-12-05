import { useEffect, useRef, useState } from "react";
import { content } from "../content";
import { hrefOf } from "../scenes";
import { Stamp } from "../../shared/components/Bits";
import { startTour } from "./Tour";
import "./ask.css";

/** Where the guide runs (penumbra/site/chat.py). Set VITE_CHAT_URL at build time for another address. */
const URL_ = (import.meta.env.VITE_CHAT_URL as string | undefined) ?? "http://127.0.0.1:5056";
const KEEP = "penumbra-ask"; // the conversation, kept for the tab
const REOPEN = "penumbra-ask-reopen"; // set when the guide itself moves the reader to another page
const t = content.ask;

interface NumberRecord {
  id: string;
  what: string;
  text: string;
  label: "result" | "pilot" | "demo" | "setup";
  model: string;
  link: string;
  read_by_hand?: boolean | null;
}

interface Reply {
  answer: string;
  refused: boolean;
  reason: string | null;
  numbers: NumberRecord[];
  links: { scene: string; title: string; link: string }[];
  quotes: { scene: string; text: string; link: string }[];
  suggestions?: string[];
  go?: boolean;
  tour?: string | null;
  compare?: { measure: string; a: NumberRecord; b: NumberRecord; difference: NumberRecord | null } | null;
}

type Turn = { question: string; reply: Reply | null; failed?: boolean };

function read<T>(key: string, fallback: T): T {
  try {
    const v = sessionStorage.getItem(key);
    return v === null ? fallback : (JSON.parse(v) as T);
  } catch {
    return fallback;
  }
}

function write(key: string, value: unknown) {
  try {
    if (value === null) sessionStorage.removeItem(key);
    else sessionStorage.setItem(key, JSON.stringify(value));
  } catch {
    // storage blocked: the conversation lives as long as the page
  }
}

/** The page and hash of a site link: "first-games.html#tr=soft" -> ["first-games", "tr=soft"]. */
function split(link: string): [string, string] {
  const [file, hash = ""] = link.split("#");
  const page = file.replace(/^\.\//, "").replace(/\.html$/, "");
  return [page === "index" ? "intro" : page, hash];
}

/** What the reader is looking at: the page and the state of its figure (the URL hash). */
function view(page: string) {
  return { page, state: Object.fromEntries(new URLSearchParams(location.hash.replace(/^#/, ""))) };
}

/** Opens a link of the site. On this page the figure changes state at once and the element is pointed at; another
 *  page is loaded, and the guide opens again there. */
function open(link: string, here: string) {
  const [page, hash] = split(link);
  if (page === here) {
    if (location.hash.replace(/^#/, "") === hash) dispatchEvent(new HashChangeEvent("hashchange"));
    else location.hash = hash;
  } else {
    write(REOPEN, true);
    location.href = `${hrefOf(page)}${hash ? `#${hash}` : ""}`;
  }
}

/** The questions the drawer offers before the first one: the general ones, then the page's own; on the story, the
 *  open slide's two first (content.story.slides[].ask). */
function starters(page: string): string[] {
  const own = (t.suggest as Record<string, string[]>)[page] ?? [];
  if (page !== "story") return [...t.tries, ...own.slice(0, 1)];
  const n = Number(new URLSearchParams(location.hash.replace(/^#/, "")).get("s") ?? "1");
  const slide = content.story.slides[n - 1] ?? content.story.slides[0];
  return [...slide.ask, ...own.slice(0, 2)];
}

/** The speech-bubble icon of the closed guide. */
function ChatIcon() {
  return (
    <svg viewBox="0 0 32 32" width="26" height="26" aria-hidden="true">
      <path d="M4 5h24v16H14l-7 6v-6H4z" fill="none" stroke="currentColor" strokeWidth="2.6" strokeLinejoin="miter" />
      <rect x="9" y="11" width="14" height="2.6" fill="currentColor" />
      <rect x="9" y="15.5" width="9" height="2.6" fill="currentColor" />
    </svg>
  );
}

/** The guide: a drawer that answers from the site's data, points at what it talks about, moves the reader, starts
 *  tours and suggests what to ask. The button is on every Penumbra page; when the guide's server does not answer, the
 *  drawer says so and can check again, and the pages work without it.
 *  Labels and links come from the reply's records, never from the model's words. */
export function Ask({ page }: { page: string }) {
  const [up, setUp] = useState(false);
  const [model, setModel] = useState<string | null>(null);
  const [opened, setOpened] = useState(false);
  const [turns, setTurns] = useState<Turn[]>(() => read<Turn[]>(KEEP, []));
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [limit, setLimit] = useState(500);
  const log = useRef<HTMLOListElement | null>(null);
  const field = useRef<HTMLTextAreaElement | null>(null);

  const [checks, setChecks] = useState(0); // a new health check each time it grows (Retry)
  const [, setHash] = useState(location.hash); // the starters follow the slide or state the reader is on

  useEffect(() => {
    const on = () => setHash(location.hash);
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);

  useEffect(() => {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 2500);
    fetch(`${URL_}/health`, { signal: ctl.signal })
      .then((r) => (r.ok ? r.json() : null))
      .then((h: { ok: boolean; model: string | null; max_question: number } | null) => {
        if (!h?.ok) return;
        setUp(true);
        setModel(h.model);
        setLimit(h.max_question);
        // open again only when the guide itself brought the reader here; a page the reader opened starts closed
        if (read(REOPEN, false)) {
          write(REOPEN, null);
          setOpened(true);
        }
      })
      .catch(() => setUp(false))
      .finally(() => clearTimeout(timer));
    return () => ctl.abort();
  }, [checks]);

  useEffect(() => {
    write(KEEP, turns.slice(-12));
    log.current?.lastElementChild?.scrollIntoView({ block: "nearest" });
  }, [turns]);

  useEffect(() => {
    if (opened) field.current?.focus();
  }, [opened]);

  const ask = async (text: string) => {
    const q = text.trim();
    if (!q || busy) return;
    setBusy(true);
    setQuestion("");
    const history = turns.map((x) => x.question).slice(-6);
    setTurns((ts) => [...ts, { question: q, reply: null }]);
    try {
      const r = await fetch(`${URL_}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q, scene: page, view: view(page), history }),
      });
      const reply = (await r.json()) as Reply;
      setTurns((ts) => [...ts.slice(0, -1), { question: q, reply }]);
      if (reply.tour) {
        setOpened(false); // the tour's bar takes over
        startTour(reply.tour);
        return;
      }
      const go = reply.links[reply.links.length - 1];
      if (go && (split(go.link)[0] === page || reply.go)) open(go.link, page);
    } catch {
      setTurns((ts) => [...ts.slice(0, -1), { question: q, reply: null, failed: true }]);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="ask zone-dark" data-open={opened}>
      {!opened ? (
        <button type="button" className="ask-toggle" onClick={() => setOpened(true)} aria-expanded="false" aria-label={t.open} title={t.open} data-target="guide-icon">
          <ChatIcon />
        </button>
      ) : (
        <section className="ask-panel" aria-label={t.title}>
          <header className="ask-head">
            <div>
              <h2>{t.title}</h2>
              <p className="ask-model mono">
                {t.runs} {model}
              </p>
            </div>
            <button type="button" className="ask-close" onClick={() => setOpened(false)} aria-label={t.close} aria-expanded="true">
              ×
            </button>
          </header>

          <p className="ask-rules">{t.rules}</p>

          {!up && (
            <div className="ask-offline" data-target="offline">
              <p className="ask-a" data-refused="true">{t.offline}</p>
              <button type="button" className="btn" onClick={() => setChecks((n) => n + 1)}>
                {t.retry}
              </button>
            </div>
          )}

          <ol className="ask-log" ref={log} aria-live="polite">
            {up && turns.length === 0 && (
              <li className="ask-try">
                <p className="mono">{t.tryTitle}</p>
                <Chips items={starters(page)} onPick={ask} />
              </li>
            )}
            {turns.map((turn, i) => (
              <li key={i}>
                <p className="ask-q">{turn.question}</p>
                {turn.failed && <p className="ask-a" data-refused="true">{t.failed}</p>}
                {!turn.failed && !turn.reply && <p className="ask-a ask-wait">{t.thinking}</p>}
                {turn.reply && <Answer reply={turn.reply} page={page} last={i === turns.length - 1} onPick={ask} />}
              </li>
            ))}
          </ol>

          <form
            className="ask-form"
            onSubmit={(e) => {
              e.preventDefault();
              ask(question);
            }}
          >
            <label className="sr-only" htmlFor="ask-q">
              {t.label}
            </label>
            <textarea
              id="ask-q"
              ref={field}
              rows={2}
              maxLength={limit}
              value={question}
              placeholder={t.placeholder}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  ask(question);
                }
              }}
            />
            <button className="btn" type="submit" disabled={!up || busy || !question.trim()}>
              {t.send}
            </button>
          </form>
          {turns.length > 0 && (
            <button type="button" className="ask-clear mono" onClick={() => setTurns([])}>
              {t.clear}
            </button>
          )}
        </section>
      )}
    </div>
  );
}

function Chips({ items, onPick, label }: { items: string[]; onPick: (q: string) => void; label?: string }) {
  if (!items.length) return null;
  return (
    <div className="ask-chips">
      {label && <p className="mono">{label}</p>}
      {items.map((q) => (
        <button key={q} type="button" onClick={() => onPick(q)}>
          {q}
        </button>
      ))}
    </div>
  );
}

function Card({ n, page }: { n: NumberRecord; page: string }) {
  return (
    <li>
      <span className="ask-num mono">{n.text}</span>
      <span className="ask-what">{n.what}</span>
      <span className="ask-meta">
        <Stamp kind={n.label}>{n.label === "pilot" ? `${content.stamps.pilot}, ${n.model}` : undefined}</Stamp>
        {n.read_by_hand && <Stamp kind="byHand" />}
        <button type="button" className="ask-link mono" onClick={() => open(n.link, page)}>
          {t.see} →
        </button>
      </span>
    </li>
  );
}

function Answer({ reply, page, last, onPick }: { reply: Reply; page: string; last: boolean; onPick: (q: string) => void }) {
  const go = reply.links[reply.links.length - 1];
  const cmp = reply.compare;
  const inCompare = new Set(cmp ? [cmp.a.id, cmp.b.id, cmp.difference?.id] : []);
  const rest = reply.numbers.filter((n) => !inCompare.has(n.id));
  return (
    <>
      <p className="ask-a" data-refused={reply.refused}>
        {reply.answer}
      </p>
      {cmp && (
        <div className="ask-compare">
          <p className="mono">{t.compare}</p>
          <ul className="ask-numbers ask-pair">
            <Card n={cmp.a} page={page} />
            <Card n={cmp.b} page={page} />
          </ul>
          {cmp.difference ? (
            <ul className="ask-numbers">
              <Card n={cmp.difference} page={page} />
            </ul>
          ) : (
            <p className="ask-what">{t.noDifference}</p>
          )}
        </div>
      )}
      {rest.length > 0 && (
        <ul className="ask-numbers">
          {rest.map((n) => (
            <Card key={n.id} n={n} page={page} />
          ))}
        </ul>
      )}
      {reply.quotes.length > 0 && (
        <details className="ask-quotes">
          <summary className="mono">{t.quotes}</summary>
          {reply.quotes.map((q, i) => (
            <blockquote key={i}>{q.text}</blockquote>
          ))}
        </details>
      )}
      {go && split(go.link)[0] !== page && (
        <button type="button" className="btn ask-go" onClick={() => open(go.link, page)}>
          {t.goTo} {go.title} →
        </button>
      )}
      {last && reply.suggestions && <Chips items={reply.suggestions} onPick={onPick} label={reply.refused ? t.tryInstead : t.follow} />}
    </>
  );
}
