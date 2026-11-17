import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// One html entry per page: the intro (index), Penumbra, Umbra, Umbra's audit page, Umbra's app and the nine scenes (src/scenes.ts).
const PAGES = ["index", "penumbra", "umbra", "umbra-audit", "umbra-app", "game", "notebooks", "model", "prompt", "channels", "first-games", "latent-lie", "study", "limits"];

// base "./": the built site works from any folder (GitHub Pages serves it under /<repo>/).
export default defineConfig({
  base: "./",
  plugins: [react()],
  build: {
    outDir: "dist",
    sourcemap: false,
    rollupOptions: { input: Object.fromEntries(PAGES.map((p) => [p, `${p}.html`])) },
  },
});
