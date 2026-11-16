// The product's pages (the html entries in vite.config.ts). Relative links: the built site works from any folder.
export const UMBRA_PAGES = [
  { id: "umbra", href: "./umbra.html", label: "Umbra" },
  { id: "umbra-how", href: "./umbra-how.html", label: "How it works" },
  { id: "umbra-demo", href: "./umbra-demo.html", label: "Demo" },
  { id: "umbra-docs", href: "./umbra-docs.html", label: "Docs" },
  { id: "umbra-limits", href: "./umbra-limits.html", label: "Limits" },
] as const;

export type UmbraPageId = (typeof UMBRA_PAGES)[number]["id"];

export const isUmbraPage = (page: string): page is UmbraPageId => UMBRA_PAGES.some((p) => p.id === page);

/** A link into the demo at a screen: demo("trace", { run: "kv_relay" }). */
export function demo(screen: string, params: Record<string, string | number> = {}): string {
  const q = new URLSearchParams({ s: screen, ...Object.fromEntries(Object.entries(params).map(([k, v]) => [k, String(v)])) });
  return `./umbra-demo.html#${q.toString()}`;
}
