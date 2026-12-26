type ModelMemory = { vram_delta_mib?: unknown } | null | undefined;

export function usedVramMib(model: ModelMemory): number {
  const used = model?.vram_delta_mib;
  return typeof used === "number" && Number.isFinite(used) ? Math.round(used) : 0;
}
