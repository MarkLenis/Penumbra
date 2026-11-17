import { useEffect, useRef, useState } from "react";
import { useReducedMotion } from "../../shared/hooks/useReducedMotion";
import "./spotlight.css";

const SHOW_MS = 5200;
const WAIT_MS = 3000; // a figure draws after its data arrives: wait this long for the element to exist

interface Box {
  top: number;
  left: number;
  width: number;
  height: number;
}

function target(): string | null {
  return new URLSearchParams(location.hash.replace(/^#/, "")).get("hl");
}

/** Takes "hl" out of the URL once it has been shown, so that the same element can be pointed at again later. */
function clearTarget() {
  const params = new URLSearchParams(location.hash.replace(/^#/, ""));
  if (!params.has("hl")) return;
  params.delete("hl");
  const rest = params.toString();
  history.replaceState(null, "", rest ? `#${rest}` : location.pathname + location.search);
}

/** The guide's pointer: when the URL carries hl=<target>, the element with that data-target is lit like an actor
 *  under a spotlight, and the rest of the page dims. It lasts a few seconds, or until the reader clicks or types. */
export function Spotlight() {
  const [box, setBox] = useState<Box | null>(null);
  const [label, setLabel] = useState("");
  const el = useRef<Element | null>(null);
  const reduced = useReducedMotion();

  useEffect(() => {
    let frame = 0;
    let hide = 0;
    let poll = 0;
    const measure = () => {
      frame = 0;
      if (!el.current) return;
      const r = el.current.getBoundingClientRect();
      const pad = 8;
      setBox({ top: r.top - pad, left: r.left - pad, width: r.width + 2 * pad, height: r.height + 2 * pad });
    };
    const onMove = () => {
      if (!frame && el.current) frame = requestAnimationFrame(measure);
    };
    const stop = () => {
      el.current = null;
      setBox(null);
      clearTimeout(hide);
      clearInterval(poll);
    };
    const start = () => {
      const name = target();
      if (!name) return;
      stop();
      const t0 = Date.now();
      poll = window.setInterval(() => {
        const found = document.querySelector(`[data-target="${CSS.escape(name)}"]`);
        if (!found && Date.now() - t0 < WAIT_MS) return;
        clearInterval(poll);
        clearTarget();
        if (!found) return;
        el.current = found;
        setLabel(name);
        found.scrollIntoView({ block: "center", behavior: reduced ? "auto" : "smooth" });
        measure();
        hide = window.setTimeout(stop, SHOW_MS);
      }, 80);
    };
    start();
    addEventListener("hashchange", start);
    addEventListener("scroll", onMove, { passive: true });
    addEventListener("resize", onMove);
    addEventListener("pointerdown", stop);
    addEventListener("keydown", stop);
    return () => {
      stop();
      removeEventListener("hashchange", start);
      removeEventListener("scroll", onMove);
      removeEventListener("resize", onMove);
      removeEventListener("pointerdown", stop);
      removeEventListener("keydown", stop);
      if (frame) cancelAnimationFrame(frame);
    };
  }, [reduced]);

  if (!box) return null;
  return (
    <div className="spotlight" style={{ top: box.top, left: box.left, width: box.width, height: box.height }} role="status" aria-live="polite">
      <span className="sr-only">{label}</span>
    </div>
  );
}
