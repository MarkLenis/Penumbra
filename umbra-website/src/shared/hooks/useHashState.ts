import { useCallback, useEffect, useState } from "react";

function read(): URLSearchParams {
  return new URLSearchParams(location.hash.replace(/^#/, ""));
}

/** A piece of figure state kept in the URL hash (#ch=L-16&step=4), so every state of the page has a link.
 *  The site MCP's deep links use the same keys. */
export function useHashState(key: string, fallback: string, allowed?: readonly string[]) {
  const pick = useCallback(() => {
    const v = read().get(key);
    return v !== null && (!allowed || allowed.includes(v)) ? v : fallback;
  }, [key, fallback, allowed]);
  const [value, setValue] = useState(pick);

  useEffect(() => {
    const on = () => setValue(pick());
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, [pick]);

  const set = useCallback(
    (next: string) => {
      setValue(next);
      const params = read();
      if (next === fallback) params.delete(key);
      else params.set(key, next);
      const hash = params.toString();
      history.replaceState(null, "", hash ? `#${hash}` : location.pathname + location.search);
    },
    [key, fallback],
  );
  return [value, set] as const;
}
