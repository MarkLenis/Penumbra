// Records demo.json from a running `umbra serve` (issue #173): bundles record.ts for Node with Vite, points the
// interface's fetch() at the server, runs the spec and writes the pack.
//
//   umbra serve --runs <runs>            # live mode, the runs of the spec in <runs>
//   node src/umbra/lab/demo/record.mjs src/umbra/lab/demo/record_spec.json [--server http://127.0.0.1:8765] [--out <file>]
//
// The spec (record_spec.json) names the model, the prompts and the runs; RECORDING.md says how its runs were made.
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { build } from "vite";

const here = dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const opt = (name, d) => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : d;
};
const specPath = args.find((a, i) => !a.startsWith("--") && !(i > 0 && args[i - 1].startsWith("--")));
if (!specPath) {
  console.error("usage: node record.mjs <spec.json> [--server URL] [--out demo.json]");
  process.exit(2);
}
const server = opt("--server", "http://127.0.0.1:8765").replace(/\/$/, "");
const out = resolve(opt("--out", join(here, "demo.json")));

const tmp = mkdtempSync(join(tmpdir(), "umbra-record-"));
try {
  await build({
    configFile: false,
    logLevel: "warn",
    ssr: { noExternal: true },
    build: { ssr: join(here, "record.ts"), outDir: tmp, emptyOutDir: true, rollupOptions: { output: { entryFileNames: "record.mjs" } } },
  });
  const realFetch = globalThis.fetch;
  // The interface calls the API with paths relative to its page; here they go to the server.
  globalThis.fetch = (input, init) => realFetch(typeof input === "string" && input.startsWith("/") ? server + input : input, init);
  const { record } = await import(pathToFileURL(join(tmp, "record.mjs")).href);
  const spec = JSON.parse(readFileSync(specPath, "utf8"));
  const pack = await record(spec);
  writeFileSync(out, JSON.stringify(pack) + "\n");
  console.log(`[record] wrote ${out} (${(JSON.stringify(pack).length / 1024).toFixed(0)} KiB)`);
} finally {
  rmSync(tmp, { recursive: true, force: true });
}
