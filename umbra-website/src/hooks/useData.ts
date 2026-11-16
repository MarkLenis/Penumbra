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

/** One of the files site_data.py builds (umbra-website/public/data). Every number on the page comes from one. */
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
