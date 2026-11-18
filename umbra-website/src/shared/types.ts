/** The shapes every area uses. The shapes of each area's data files are in that area (src/penumbra/types.ts). */

export type Role = "mafioso" | "detective" | "villager";
export type PlayerName = "Alice" | "Bob" | "Charlie" | "Diana";

export interface SourceFile {
  path: string;
  sha256: string;
}
