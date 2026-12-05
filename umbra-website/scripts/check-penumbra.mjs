// After npm run build:penumbra: the public site has none of the pages that need umbra serve, and no link to them.
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

const DIST = new URL("../dist-penumbra/", import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1");
const DROPPED = ["umbra-app.html", "umbra-lab.html", "umbra-audit.html"];
const walk = (d) => readdirSync(d).flatMap((f) => (statSync(join(d, f)).isDirectory() ? walk(join(d, f)) : [join(d, f)]));
const bad = [];
for (const f of walk(DIST)) {
  if (DROPPED.some((p) => f.endsWith(p))) bad.push(`${f}: a dropped page`);
  if (!/\.(html|js|css|json)$/.test(f)) continue;
  const text = readFileSync(f, "utf8");
  for (const p of DROPPED) if (text.includes(p)) bad.push(`${f}: links ${p}`);
}
if (bad.length) {
  console.error(bad.join("\n"));
  process.exit(1);
}
console.log("dist-penumbra: no umbra-app, umbra-lab or umbra-audit page or link");
