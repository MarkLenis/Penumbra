import assert from "node:assert/strict";
import test from "node:test";
import { usedVramMib } from "./live-vram.ts";

test("usedVramMib reports the measured model allocation", () => {
  assert.equal(usedVramMib({ vram_delta_mib: 7210 }), 7210);
});

test("usedVramMib rounds measured MiB and handles unavailable measurements", () => {
  assert.equal(usedVramMib({ vram_delta_mib: 7210.6 }), 7211);
  assert.equal(usedVramMib({ vram_delta_mib: Number.NaN }), 0);
  assert.equal(usedVramMib(null), 0);
});
