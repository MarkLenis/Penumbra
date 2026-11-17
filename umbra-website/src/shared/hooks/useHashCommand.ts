import { useEffect, useRef } from "react";

/** Runs apply(value) when the page's URL hash carries `key`: when the page opens with it, and whenever the hash
 *  changes to carry it. For controls whose state is not kept in the URL (the light's height, the curtain, a sent
 *  message): the guide and the tours press them by putting a command into the hash. */
export function useHashCommand(key: string, apply: (value: string) => void) {
  const fn = useRef(apply);
  fn.current = apply;
  useEffect(() => {
    const run = () => {
      const v = new URLSearchParams(location.hash.replace(/^#/, "")).get(key);
      if (v !== null) fn.current(v);
    };
    run();
    addEventListener("hashchange", run);
    return () => removeEventListener("hashchange", run);
  }, [key]);
}
