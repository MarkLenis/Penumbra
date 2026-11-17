import en from "./en.json";

/** The words every area uses: roles, stamps, the navbar, the intro and the pages' names. Each area has its own
 *  en.json beside this one (src/penumbra/content, src/umbra/content) and merges it with these. A translation is one
 *  more file with the same keys in each area. */
export const content = en;

/** Fills {name} slots: fill("Step {n} of {total}", { n: 3, total: 13 }). */
export function fill(template: string, values: Record<string, string | number>): string {
  return template.replace(/\{(\w+)\}/g, (whole, key: string) => (key in values ? String(values[key]) : whole));
}

/** The id the guide uses for a thing with a name: lower case, runs of other characters made one "-". The same rule
 *  as slug() in penumbra/site/tools.py, so that both sides name the same element. */
export function slug(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

/** Splits a template at its {name} slots, so a slot can be filled with a React node. */
export function parts(template: string): { text?: string; slot?: string }[] {
  return template
    .split(/(\{\w+\})/g)
    .filter(Boolean)
    .map((piece) => (/^\{\w+\}$/.test(piece) ? { slot: piece.slice(1, -1) } : { text: piece }));
}
