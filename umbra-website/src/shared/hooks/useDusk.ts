import { useEffect } from "react";

/** Sets --dusk on the page from the scroll position. Every block names where it rests (data-dusk, 0 = paper,
 *  1 = ink) and takes the light or dark token set (zone-light / zone-dark) that reads on that background.
 *
 *  Between two blocks the value moves only in the gap between the end of one block's content and the start of
 *  the next one's: the ramp starts when the upper content is nearly off the top of the window and ends when the
 *  lower content is about to enter at the bottom. So a block's text never sits on a background far from its own
 *  resting value. A light-to-dark crossing needs a gap of about one window for that (the Interval spacer);
 *  narrower gaps (light to light) get a short ramp centred in the gap. */
export function useDusk() {
  useEffect(() => {
    let frame = 0;
    const update = () => {
      frame = 0;
      const vh = innerHeight;
      const blocks = [...document.querySelectorAll<HTMLElement>("[data-dusk]")];
      if (!blocks.length) return;
      const stops = blocks.map((el) => {
        const r = el.getBoundingClientRect();
        const cs = getComputedStyle(el);
        return {
          dusk: Number(el.dataset.dusk),
          contentTop: r.top + parseFloat(cs.paddingTop),
          contentBottom: r.bottom - parseFloat(cs.paddingBottom),
        };
      });
      let dusk = stops[0].dusk;
      for (let i = 0; i + 1 < stops.length; i++) {
        const a = stops[i];
        const b = stops[i + 1];
        // window positions, in scroll pixels from now: start when a's content bottom reaches 10% of the window,
        // end when b's content top reaches 90%
        const start = a.contentBottom - 0.1 * vh;
        const end = b.contentTop - 0.9 * vh;
        const mid = (start + end) / 2;
        const ramp = Math.max(end - start, 0.3 * vh);
        const t = Math.min(1, Math.max(0, (ramp / 2 - mid) / ramp));
        if (t <= 0) break;
        dusk = a.dusk + (b.dusk - a.dusk) * t * t * (3 - 2 * t);
      }
      const root = document.documentElement;
      root.style.setProperty("--dusk", dusk.toFixed(3));
      root.dataset.lights = dusk < 0.5 ? "up" : "down";
    };
    const on = () => {
      if (!frame) frame = requestAnimationFrame(update);
    };
    update();
    addEventListener("scroll", on, { passive: true });
    addEventListener("resize", on);
    return () => {
      removeEventListener("scroll", on);
      removeEventListener("resize", on);
      if (frame) cancelAnimationFrame(frame);
    };
  }, []);
}
