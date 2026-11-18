import { readdirSync } from "node:fs";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// One html entry per page, found in this folder: index.html (the intro), the Penumbra pages (penumbra.html and one
// per scene) and the Umbra pages (umbra.html, umbra-*.html). A new page needs no edit here.
const PAGES = readdirSync(import.meta.dirname).filter((f) => f.endsWith(".html"));

// base "./": the built site works from any folder (GitHub Pages serves it under /<repo>/).
export default defineConfig({
  base: "./",
  plugins: [react()],
  build: {
    outDir: "dist",
    sourcemap: false,
    rollupOptions: { input: Object.fromEntries(PAGES.map((f) => [f.replace(/\.html$/, ""), f])) },
  },
});
