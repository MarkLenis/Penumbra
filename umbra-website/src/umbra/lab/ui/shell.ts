// What every screen can ask the frame for: the density, navigation, the How to repeat drawer, the tour step and the
// width class (narrow below 1280 px, compact below 1500 px, short below 900 px of height).
import { createContext, useContext } from "react";
import type { Density } from "./bits";
import type { RepeatCode } from "./bits";

export type ScreenId = "doctor" | "inspector" | "runs" | "probe" | "compare" | "context" | "steering" | "reports" | "settings" | "connect";

export interface Shell {
  density: Density;
  setDensity: (d: Density) => void;
  nav: (s: ScreenId) => void;
  openRepeat: (title: string, code: RepeatCode) => void;
  tourStep: number;
  narrow: boolean;
  compact: boolean;
  short: boolean;
}

export const ShellContext = createContext<Shell | null>(null);

export function useShell(): Shell {
  const v = useContext(ShellContext);
  if (!v) throw new Error("useShell outside ShellContext");
  return v;
}
