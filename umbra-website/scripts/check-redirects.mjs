import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

const output = process.argv[2];
assert.ok(output, "Pass the Vite output directory (dist or dist-penumbra).");

const redirects = [
  "penumbra.html",
  "question.html",
  "game.html",
  "notebooks.html",
  "channels.html",
  "model.html",
  "prompt.html",
  "setup.html",
  "study.html",
  "pilot.html",
  "first-games.html",
  "leakage.html",
  "latent-lie.html",
  "beyond.html",
  "findings.html",
  "limits.html",
];

for (const file of redirects) {
  const html = readFileSync(join(output, file), "utf8");
  assert.match(html, /location\.replace\("\.\/story\.html#s=\d+"\)/, `${file} should keep its story redirect`);
  assert.doesNotMatch(html, /rel=["']canonical["']/, `${file} must not reference an unbuilt story asset`);
}

const assets = join(output, "assets");
assert.ok(
  !readdirSync(assets).some((file) => file.endsWith(".html")),
  "Vite must not copy HTML source pages into assets/",
);
console.log(`Checked ${redirects.length} redirect pages in ${output}; no HTML assets were copied.`);
