import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const css = await readFile(new URL("../src/umbra/app/chain.css", import.meta.url), "utf8");
const mobile = css.match(/@media \(max-width: 760px\) \{([\s\S]*)\n\}/)?.[1];

test("app mobile layout removes the desktop minimum width", () => {
  assert.ok(mobile, "mobile breakpoint exists");
  assert.match(mobile, /\.uc\s*\{[^}]*min-width:\s*0/s);
  assert.match(mobile, /\.uc\s*\{[^}]*overflow:\s*hidden/s);
});

test("app mobile layout exposes navigation and touch-sized controls", () => {
  assert.ok(mobile, "mobile breakpoint exists");
  assert.match(mobile, /\.uc-side\.mobile-open/);
  assert.match(mobile, /\.uc-side-backdrop/);
  assert.match(mobile, /\.uc-btn,[\s\S]*?min-height:\s*44px/);
  assert.match(mobile, /\.uc button\s*\{[^}]*min-width:\s*44px/s);
});

test("app mobile layout stacks run and reader content", () => {
  assert.ok(mobile, "mobile breakpoint exists");
  assert.match(mobile, /\.uc-runrow\s*\{[^}]*grid-template-columns:\s*minmax\(0, 1fr\)/s);
  assert.match(mobile, /\.uc-grid22\s*\{[^}]*grid-template-columns:\s*minmax\(0, 1fr\)\s*!important/s);
});
