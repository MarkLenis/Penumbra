import test from "node:test";
import assert from "node:assert/strict";
import { steeringWarnings } from "../src/umbra/lab/data/steeringWarnings.ts";

const skipped = "skipped measured layer(s) 35 (direction.36): llama.cpp applies only direction.1..direction.35";

test("hides direction export warning when the selected steering window excludes that layer", () => {
  assert.deepEqual(steeringWarnings([skipped], [], { layer_start: 8, layer_end: 20 }), []);
});

test("keeps warning when the selected window includes the skipped layer or has no bound", () => {
  assert.deepEqual(steeringWarnings([skipped], [], { layer_start: 8, layer_end: 35 }), [{ head: "", text: skipped }]);
  assert.deepEqual(steeringWarnings([skipped], [], {}), [{ head: "", text: skipped }]);
});

test("keeps steer response warnings", () => {
  const warning = "other steer warning";
  assert.deepEqual(steeringWarnings([skipped], [warning], { layer_end: 20 }), [{ head: "", text: warning }]);
});

test("keeps a warning when only a later skipped layer is inside the window", () => {
  const multiple = skipped.replace("35 (direction.36)", "0 (direction.0), 35 (direction.36)");
  assert.deepEqual(steeringWarnings([multiple], [], { layer_start: 30, layer_end: 35 }), [{ head: "", text: multiple }]);
});
