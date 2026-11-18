import { useEffect, useState } from "react";

/** Whether a media query matches now, kept up to date. Figures use it to switch to their portrait layout. */
export function useMedia(query: string): boolean {
  const [hit, setHit] = useState(() => typeof matchMedia === "function" && matchMedia(query).matches);
  useEffect(() => {
    const mq = matchMedia(query);
    const on = () => setHit(mq.matches);
    on();
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, [query]);
  return hit;
}

/** The phone layout of the figures: the same breakpoint as the CSS (34rem). */
export const NARROW = "(max-width: 34rem)";
