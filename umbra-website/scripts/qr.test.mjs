// npm test: the address of the story's QR code (src/penumbra/story/qr.ts).
import assert from "node:assert/strict";
import { test } from "node:test";
import { deckAddress } from "../src/penumbra/story/qr.ts";

test("the code opens the public deck", () => {
  assert.equal(deckAddress("https://site.example.net/"), "https://site.example.net/story.html");
  assert.equal(deckAddress("https://site.example.net"), "https://site.example.net/story.html");
  assert.equal(deckAddress("https://example.org/penumbra/"), "https://example.org/penumbra/story.html");
});

test("no public address, no code", () => {
  assert.equal(deckAddress(undefined), null);
  assert.equal(deckAddress(""), null);
  assert.equal(deckAddress("./"), null);
});
