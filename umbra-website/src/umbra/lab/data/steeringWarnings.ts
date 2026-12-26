import type { Warning } from "./types";

const skippedLayer = /(\d+) \(direction\.\d+\)/g;

export function steeringWarnings(directionWarnings: unknown, steerWarnings: unknown, cvec: { layer_start?: unknown; layer_end?: unknown }): Warning[] {
  const lo = typeof cvec.layer_start === "number" ? cvec.layer_start : null;
  const hi = typeof cvec.layer_end === "number" ? cvec.layer_end : null;
  const fromDirection = Array.isArray(directionWarnings) ? directionWarnings : [];
  const fromSteer = Array.isArray(steerWarnings) ? steerWarnings : [];
  const visible = fromDirection.filter((raw) => {
    if (lo === null && hi === null) return true;
    const text = String(raw);
    if (!text.startsWith("skipped measured layer(s) ")) return true;
    const layers = [...text.matchAll(skippedLayer)].map((match) => Number(match[1]));
    return layers.length === 0 || layers.some((layer) => (lo === null || layer >= lo) && (hi === null || layer <= hi));
  });
  return [...visible, ...fromSteer].map((text) => ({ head: "", text: String(text) }));
}
