import { createHash } from "node:crypto";
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import react from "@vitejs/plugin-react";
import { defineConfig, type Plugin } from "vite";

// Pages that are not on the public site (npm run build:penumbra, mode "penumbra"): Umbra's app, lab and audit need
// umbra serve on the reader's machine.
const LOCAL_ONLY = ["umbra-app.html", "umbra-lab.html", "umbra-audit.html"];

// One html entry per page, found in this folder: index.html (the intro), the Penumbra pages (penumbra.html and one
// per scene) and the Umbra pages (umbra.html, umbra-*.html). A new page needs no edit here.
const pages = (mode: string) =>
  readdirSync(import.meta.dirname).filter((f) => f.endsWith(".html") && !(mode === "penumbra" && LOCAL_ONLY.includes(f)));

// The public site's headers (public/staticwebapp.config.json, Azure Static Web Apps): the CSP lets the pages call the
// guide (VITE_CHAT_URL) and run the inline redirect scripts of the old pages, by their hashes, and nothing else.
function staticWebAppHeaders(chatUrl: string | undefined): Plugin {
  let outDir = "";
  return {
    name: "static-web-app-headers",
    apply: "build",
    configResolved(config) {
      outDir = resolve(config.root, config.build.outDir);
    },
    closeBundle() {
      const file = join(outDir, "staticwebapp.config.json");
      const config = JSON.parse(readFileSync(file, "utf8"));
      const hashes = new Set<string>();
      for (const f of readdirSync(outDir).filter((f) => f.endsWith(".html"))) {
        for (const m of readFileSync(join(outDir, f), "utf8").matchAll(/<script>([\s\S]*?)<\/script>/g)) {
          hashes.add(`'sha256-${createHash("sha256").update(m[1]).digest("base64")}'`);
        }
      }
      const guide = chatUrl ? ` ${new URL(chatUrl).origin}` : "";
      config.globalHeaders["Content-Security-Policy"] = config.globalHeaders["Content-Security-Policy"]
        .replace("script-src 'self'", ["script-src 'self'", ...hashes].join(" "))
        .replace("connect-src 'self'", `connect-src 'self'${guide}`);
      writeFileSync(file, JSON.stringify(config, null, 2) + "\n");
    },
  };
}

// Mode "penumbra" (npm run build:penumbra): the public site, Penumbra's pages only (docs/azure_deploy_plan.md). No
// secrets go in. The addresses come from the environment at build time (deploy/azure/deploy.ps1):
//   VITE_CHAT_URL        the guide's HTTPS address (Azure Container Apps)
//   VITE_PUBLIC_URL      the site's address, ending in /: the QR code on the story's last slide
//   VITE_UMBRA_DOCS_URL  where Umbra's button leads: its install docs (default below; decided 2026-12-05, temporary)
const UMBRA_DOCS = "https://github.com/MarkLenis/Penumbra/blob/main/umbra/README.md";
const publicSite = (mode: string) =>
  mode === "penumbra"
    ? {
        "import.meta.env.VITE_DEPLOY": JSON.stringify("penumbra"),
        "import.meta.env.VITE_UMBRA_DOCS_URL": JSON.stringify(process.env.VITE_UMBRA_DOCS_URL || UMBRA_DOCS),
      }
    : {};

// base "./": the built site works from any folder (GitHub Pages serves it under /<repo>/).
export default defineConfig(({ mode }) => ({
  base: "./",
  define: publicSite(mode),
  plugins: [
    react(),
    ...(mode === "penumbra"
      ? [staticWebAppHeaders(process.env.VITE_CHAT_URL)]
      : []),
  ],
  build: {
    outDir: mode === "penumbra" ? "dist-penumbra" : "dist",
    sourcemap: false,
    rollupOptions: { input: Object.fromEntries(pages(mode).map((f) => [f.replace(/\.html$/, ""), f])) },
  },
}));
