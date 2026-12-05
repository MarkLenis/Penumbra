import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Umbra's MVP interface (src/umbra/lab/) on its own: `npm run build:lab` writes index.html, assets/ and fonts into
// umbra/src/umbra/static/, the folder `umbra serve`, `umbra open` and `umbra demo` serve (DEFAULT_STATIC_DIR in
// umbra/src/umbra/serve/http.py). The same app is also a page of the site, umbra-lab.html, built by vite.config.ts.
export default defineConfig({
  root: "src/umbra/lab",
  base: "./",
  plugins: [react()],
  server: {
    // npm run dev:lab next to `umbra serve`: the API calls go to it, the page reloads on edits.
    proxy: { "/api": "http://127.0.0.1:8765", "/reports": "http://127.0.0.1:8765" },
  },
  build: {
    outDir: "../../../../umbra/src/umbra/static",
    emptyOutDir: true,
    sourcemap: false,
    chunkSizeWarningLimit: 800, // one local bundle served from disk, not split on purpose
  },
});
