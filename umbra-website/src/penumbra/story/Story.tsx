import { useCallback, useEffect, useRef, useState } from "react";
import { Navbar } from "../../shared/components/Navbar";
import { content, fill } from "../content";
import { useData } from "../data";
import type { Game32b, Story } from "../types";
import { SLIDES, type SlideCtx } from "./slides";
import "./story.css";

const t = content.story;

/** The slide in the URL, counted from 1: "#s=5" (the guide reads it and sets it, with "hl" to point at a part of the
 *  slide); a bare "#5" still opens slide 5. */
export function slideOfHash(hash = location.hash): number {
  const raw = hash.replace(/^#/, "");
  const n = Number(new URLSearchParams(raw).get("s") ?? raw);
  return Number.isInteger(n) && n >= 1 && n <= SLIDES.length ? n - 1 : 0;
}

/** Keys typed into the guide, a text field or a pressed control are theirs, not the deck's. */
function theirs(e: KeyboardEvent): boolean {
  const el = e.target as HTMLElement | null;
  if (!el?.closest) return false;
  if (el.closest(".ask, input, textarea, select, [contenteditable='true']")) return true;
  return (e.key === "Enter" || e.key === " ") && !!el.closest("a, button, [role='button']");
}

/** The 5-minute story (story.html): the research as a short deck for a talk. One slide at a time, its builds one
 *  step at a time; → / Space / PageDown go on, ← / PageUp go back (presentation clickers send PageDown and PageUp),
 *  Home and End jump, F is full screen, N shows the speaker notes and a timer. A swipe works on touch. The site's
 *  bar is on top; the guide's icon sits in the bottom right corner (Overlays). Every number comes from story.json
 *  and game_32b.json (site_data.py); the words from content.story. */
export function StoryPage() {
  const story = useData<Story>("story");
  const game = useData<Game32b>("game_32b");
  if (!story.data || !game.data) {
    return (
      <main className="story zone-dark" data-zone="dark">
        <p className="st-loading mono">{story.error ?? game.error ?? t.ui.loading}</p>
      </main>
    );
  }
  return <Deck story={story.data} game={game.data} />;
}

function Deck({ story, game }: { story: Story; game: Game32b }) {
  const [at, setAt] = useState<{ i: number; step: number }>(() => ({ i: slideOfHash(), step: 0 }));
  const [notes, setNotes] = useState(false);
  const [start] = useState(() => Date.now());
  const [now, setNow] = useState(() => Date.now());
  const slide = SLIDES[at.i];
  const words = t.slides.find((w) => w.id === slide.id) ?? t.slides[0];

  const go = useCallback((delta: 1 | -1) => {
    setAt(({ i, step }) => {
      if (delta > 0) {
        if (step + 1 < SLIDES[i].steps) return { i, step: step + 1 };
        return i + 1 < SLIDES.length ? { i: i + 1, step: 0 } : { i, step };
      }
      if (step > 0) return { i, step: step - 1 };
      // going back lands on the last step of the slide before, as it was left
      return i > 0 ? { i: i - 1, step: SLIDES[i - 1].steps - 1 } : { i, step };
    });
  }, []);
  const jump = useCallback((i: number) => setAt({ i, step: 0 }), []);
  const setStep = useCallback((step: number) => setAt(({ i }) => ({ i, step: Math.max(0, Math.min(step, SLIDES[i].steps - 1)) })), []);

  useEffect(() => {
    // the slide goes into the URL; whatever else the hash holds (the guide's "hl") stays
    const params = new URLSearchParams(location.hash.replace(/^#/, "").includes("=") ? location.hash.replace(/^#/, "") : "");
    if (params.get("s") !== String(at.i + 1)) {
      params.set("s", String(at.i + 1));
      history.replaceState(null, "", `#${params.toString()}`);
    }
    const dark = SLIDES[at.i].zone === "dark";
    document.documentElement.style.setProperty("--dusk", dark ? "1" : "0");
    document.documentElement.dataset.lights = dark ? "down" : "up";
    document.title = `${words.title} · ${t.page}`;
  }, [at.i, words.title]);

  useEffect(() => {
    const onHash = () => setAt((cur) => (slideOfHash() === cur.i ? cur : { i: slideOfHash(), step: 0 }));
    const onKey = (e: KeyboardEvent) => {
      if (e.altKey || e.ctrlKey || e.metaKey || theirs(e)) return;
      const k = e.key;
      if (["ArrowRight", "ArrowDown", "PageDown", " ", "Enter"].includes(k)) {
        e.preventDefault();
        go(1);
      } else if (["ArrowLeft", "ArrowUp", "PageUp", "Backspace"].includes(k)) {
        e.preventDefault();
        go(-1);
      } else if (k === "Home") jump(0);
      else if (k === "End") jump(SLIDES.length - 1);
      else if (k === "f" || k === "F") {
        if (document.fullscreenElement) void document.exitFullscreen();
        else void document.documentElement.requestFullscreen?.().catch(() => undefined);
      } else if (k === "n" || k === "N") setNotes((v) => !v);
    };
    addEventListener("hashchange", onHash);
    addEventListener("keydown", onKey);
    return () => {
      removeEventListener("hashchange", onHash);
      removeEventListener("keydown", onKey);
    };
  }, [go, jump]);

  useEffect(() => {
    if (!notes) return;
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [notes]);

  // a horizontal swipe of 50 px or more turns the page
  const touch = useRef<{ x: number; y: number } | null>(null);
  const onPointerDown = (e: React.PointerEvent) => {
    if (e.pointerType === "touch") touch.current = { x: e.clientX, y: e.clientY };
  };
  const onPointerUp = (e: React.PointerEvent) => {
    const s = touch.current;
    touch.current = null;
    if (!s || (e.target as HTMLElement).closest?.("button, a, [role='button']")) return;
    const dx = e.clientX - s.x;
    if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(e.clientY - s.y)) go(dx < 0 ? 1 : -1);
  };

  const ctx: SlideCtx = { story, game, step: at.step, setStep, jump };
  const secs = Math.floor((now - start) / 1000);
  const clock = `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2, "0")}`;

  return (
    <main
      className={`story zone-${slide.zone}`}
      data-zone={slide.zone}
      data-slide={slide.id}
      data-step={at.step}
      onPointerDown={onPointerDown}
      onPointerUp={onPointerUp}
    >
      <Navbar area="penumbra" page="story">
        <p className="st-count mono" aria-hidden="true">
          {fill(t.ui.count, { n: at.i + 1, total: SLIDES.length })}
        </p>
      </Navbar>

      <section
        className="st-slide"
        key={slide.id}
        aria-roledescription="slide"
        aria-label={fill(t.ui.slide, { n: at.i + 1, title: words.title })}
      >
        {slide.render(ctx)}
      </section>

      <footer className="st-bar">
        <ol className="st-progress" aria-label={t.page}>
          {SLIDES.map((s, i) => (
            <li key={s.id}>
              <button
                type="button"
                data-on={i === at.i}
                data-done={i < at.i}
                aria-current={i === at.i ? "step" : undefined}
                aria-label={fill(t.ui.slide, { n: i + 1, title: t.slides.find((w) => w.id === s.id)?.title ?? s.id })}
                onClick={() => jump(i)}
              />
            </li>
          ))}
        </ol>
        <div className="st-arrows">
          <button type="button" className="st-arrow" onClick={() => go(-1)} disabled={at.i === 0 && at.step === 0} aria-label={t.ui.prev}>
            ←
          </button>
          <button
            type="button"
            className="st-arrow st-next"
            onClick={() => go(1)}
            disabled={at.i === SLIDES.length - 1 && at.step === slide.steps - 1}
            aria-label={t.ui.next}
          >
            →
          </button>
        </div>
      </footer>

      {notes && (
        <aside className="st-notes zone-dark" aria-label={t.ui.notes}>
          <p className="st-notes-head mono">
            <span>{t.ui.notes}</span>
            <span>{fill(t.ui.timer, { t: clock })}</span>
          </p>
          <p>{slide.notes(ctx)}</p>
        </aside>
      )}
    </main>
  );
}
