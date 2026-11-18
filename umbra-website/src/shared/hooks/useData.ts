import { useEffect, useState } from "react";

const cache = new Map<string, Promise<unknown>>();

function load<T>(name: string): Promise<T> {
  let p = cache.get(name);
  if (!p) {
    p = fetch(`${import.meta.env.BASE_URL}data/${name}.json`).then((r) => {
      if (!r.ok) throw new Error(`${name}.json: ${r.status}`);
      return r.json();
    });
    cache.set(name, p);
  }
  return p as Promise<T>;
}

/** A JSON file under umbra-website/public/data/, by its path there without ".json" ("penumbra/channels"). Each area
 *  keeps its files in its own folder and wraps this hook (src/penumbra/data.ts). */
export function useData<T>(name: string): { data: T | null; error: string | null } {
  const [state, setState] = useState<{ data: T | null; error: string | null }>({ data: null, error: null });
  useEffect(() => {
    let alive = true;
    load<T>(name).then(
      (data) => {
        if (alive) setState({ data, error: null });
      },
      (err: unknown) => {
        if (alive) setState({ data: null, error: String(err) });
      },
    );
    return () => {
      alive = false;
    };
  }, [name]);
  return state;
}
