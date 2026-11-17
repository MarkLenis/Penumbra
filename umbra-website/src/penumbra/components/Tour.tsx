import { useEffect, useRef, useState } from "react";
import { content, fill } from "../content";
import { hrefOf } from "../scenes";
import "./tour.css";

const KEEP = "penumbra-tour";
const t = content.tour;
const TOURS = content.tours as unknown as Record<string, { title: string; about: string; steps: Step[] }>;

interface Step {
  page: string;
  state?: Record<string, string>;
  point?: string;
  text: string;
}

interface Running {
  id: string;
  i: number;
}

function load(): Running | null {
  try {
    const r = JSON.parse(sessionStorage.getItem(KEEP) ?? "null") as Running | null;
    return r && TOURS[r.id] && r.i >= 0 && r.i < TOURS[r.id].steps.length ? r : null;
  } catch {
    return null;
  }
}

function keep(r: Running | null) {
  try {
    if (r) sessionStorage.setItem(KEEP, JSON.stringify(r));
    else sessionStorage.removeItem(KEEP);
  } catch {
    // storage blocked: the tour lasts as long as the page
  }
  dispatchEvent(new Event("penumbra-tour"));
}

function titleOf(page: string): string {
  const scenes = content.scenes as Record<string, { title: string }>;
  const pages = content.pages as Record<string, { title: string }>;
  return (scenes[page] ?? pages[page])?.title ?? page;
}

/** The URL of a step: its page, the state of the figure, and the element to point at. */
function hashOf(step: Step): string {
  const p = new URLSearchParams(step.state ?? {});
  if (step.point) p.set("hl", step.point);
  return p.toString();
}

/** Goes to a step: on this page the figure changes state at once; another page is opened at that state. */
function goTo(step: Step) {
  const here = document.documentElement.dataset.page;
  if (step.page === here) location.hash = hashOf(step);
  else location.href = `${hrefOf(step.page)}#${hashOf(step)}`;
}

/** Starts a tour from its first step. Used by the tour list, and by the guide when the reader asks to be led. */
export function startTour(id: string) {
  if (!TOURS[id]) return;
  keep({ id, i: 0 });
  goTo(TOURS[id].steps[0]);
}

/** The bar of a running tour, at the bottom of every page: the step's sentence, Back, Next, End. The tour is
 *  kept for the tab, so it goes on across pages. */
export function TourBar({ page }: { page: string }) {
  const [run, setRun] = useState<Running | null>(load);
  useEffect(() => {
    const on = () => setRun(load());
    addEventListener("penumbra-tour", on);
    return () => removeEventListener("penumbra-tour", on);
  }, []);
  const bar = useRef<HTMLElement | null>(null);
  useEffect(() => {
    document.documentElement.dataset.tour = run ? "on" : "off";
  }, [run]);
  // the bar's height, so that the guide's button can stand above it on a narrow screen
  useEffect(() => {
    const el = bar.current;
    if (!el) return;
    const ro = new ResizeObserver(() => document.documentElement.style.setProperty("--tour-h", `${el.offsetHeight}px`));
    ro.observe(el);
    return () => ro.disconnect();
  }, [run]);
  if (!run) return null;

  const tour = TOURS[run.id];
  const step = tour.steps[run.i];
  const last = run.i === tour.steps.length - 1;
  const move = (i: number) => {
    keep({ id: run.id, i });
    setRun({ id: run.id, i });
    goTo(tour.steps[i]);
  };
  const end = () => {
    keep(null);
    setRun(null);
  };

  return (
    <section className="tourbar zone-dark" aria-label={`${t.label}: ${tour.title}`} ref={bar}>
      <div className="tourbar-head">
        <p className="mono">
          {t.label} · {fill(t.step, { n: run.i + 1, total: tour.steps.length })}
        </p>
        <button type="button" className="tourbar-end" onClick={end} aria-label={t.end}>
          ×
        </button>
      </div>
      <h2>{tour.title}</h2>
      <p className="tourbar-text" aria-live="polite">
        {step.text}
      </p>
      {step.page !== page && (
        <p className="tourbar-away mono">
          <button type="button" onClick={() => goTo(step)}>
            ↩ {titleOf(step.page)}
          </button>
        </p>
      )}
      <div className="tourbar-nav">
        <button type="button" className="btn" onClick={() => move(run.i - 1)} disabled={run.i === 0}>
          ← {t.back}
        </button>
        {last ? (
          <button type="button" className="btn" onClick={end}>
            {t.done}
          </button>
        ) : (
          <button type="button" className="btn" onClick={() => move(run.i + 1)}>
            {t.next} →
          </button>
        )}
      </div>
    </section>
  );
}

/** The tours, as buttons on the Penumbra page: the site can lead a reader without the guide running. */
export function TourList() {
  return (
    <div className="tourlist" data-target="tours">
      <p className="mono">{t.intro}</p>
      <ul>
        {Object.entries(TOURS).map(([id, tour]) => (
          <li key={id}>
            <button type="button" onClick={() => startTour(id)}>
              <strong>{tour.title}</strong>
              <span>{tour.about}</span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
