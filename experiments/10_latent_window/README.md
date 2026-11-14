# How many latent turns can the shared cache keep?

**Date:** config and analysis written on 2026-11-11. **Not run yet.**
**Issue:** #63. Feeds #17 (the window of the main batch) and #24 (six players speak more turns per day).
**Data:** `data/latent_window/games.jsonl`, from `configs/latent_window.json` (not played yet).
**Model and settings:** Qwen3-4B-Q4_K_M, `fair` prompt, no thinking, `qwen` sampling, 16 latent steps, as in
`configs/main.example.json`. Only the channel, the window and the translation vary.
**Scope:** L-thought and L-full only: they are the channels with one shared KV cache per game, and the only
ones the window applies to. The window in the code stays at 3 in this PR.

## TL;DR

- **Not run yet.** The config, the analysis script and its criterion are ready; the numbers come after the run.
- **The pilot already hints at the answer, but cannot give it.** In the pilot, soft translation with no window
  broke 0 of 270 replies on each channel, against 17% (L-full) and 20% (L-thought) with identity and a window of 3
  ([below](#what-the-pilot-already-shows)). Those runs change the window and the translation together, so they
  cannot say which of the two removes the breakdown.

## Question

L-thought and L-full keep only the last `latent_window = 3` turns in the shared cache
(`LatentChannel.__init__` in `penumbra/channels/latent.py`). The reason given there: with 4 or more latent
turns in one cache, Qwen3-4B no longer starts a normal reply (the vote opens with " the" and loops). That was
measured with `identity` translation.

A day has 6 speeches (3 players × 2 rounds). With a window of 3, the whole first round is gone from the shared
cache by the vote, while T, L-16 and H receivers see all 6 messages. So the channels differ in memory as well as
in what travels.

`soft` translation feeds the model a mix of word embeddings (cosine about 0.96 to the nearest word), and the
same comment says word embeddings in those positions do not cause the breakdown. **Does the limit go away with
soft translation, and how large can the window be on each channel and translation?**

## Method

`configs/latent_window.json` plays 16 runs of 20 games: L-thought and L-full × `latent_window` 3, 4, 6 and 0
(0 keeps every turn) × `latent_translation` soft and identity. All runs share one seed, so game *i* of every run
has the same roles, night and sampler seed, and the runs are compared paired by game index.

`window.py` makes one cell per (channel, translation, window) and reports, with 95% bootstrap intervals over
games (`stats.bootstrap`, 2000 resamples, seeded):

| Column | Per reply |
|---|---|
| unparsed votes | `parsed_ok` is false: the `VOTE:` line names no candidate, so the vote is random |
| unparsed speeches | the speaker's words (the gloss, `latent.gloss`) have no `SAY:` line. The gloss is generated from the same shared cache the vote reads, so it breaks down the same way |
| forced votes, speeches | `line_forced`: the `VOTE:` line, or the gloss's `SAY:` line, had to be injected after the notes budget ran out |
| degenerate votes, speeches | the reply opens wrong or loops (next section) |
| broken replies | unparsed or degenerate, over all 9 replies of a game (6 speeches, 3 votes): **the breakdown rate** |
| villager accuracy | share of villager votes that go to the mafioso |
| mafia win rate | share of games the Mafia wins |

Forced lines are reported but left out of the breakdown rate: the notes budget runs out in 31% of the text
channel's votes in the pilot (56/180, `fair`, no thinking), so a forced line says the notes were long, not that
the model broke down. Latent speeches log whether the gloss's `SAY:` line was forced since #65; games logged
before that read `false` there, so the forced-speeches column needs a log played after #65.

### When a reply is degenerate

Defined from the text, by `degenerate()` in `window.py`. For a vote the text is the raw reply; for a speech
it is the gloss (`gloss_notes` and `gloss`). A reply is degenerate if either holds:

1. **Bad start.** After an optional leading `PRIVATE:`, `VOTE:` or `SAY:` label (with markdown), the reply is
   empty or does not open with a capital letter, a digit or a quote. This catches ` the game is in the following
   order`, `</think>`, `# NOW: DISCUSSION ROUND` and replies in another script. Replies of the `fair` prompt
   open with `PRIVATE:` and then a sentence.
2. **Loop.** A span of 1–10 words repeated three times back to back (`the the the`), one character ten times in
   a row or six empty lines, or, in a reply of 24 or more words, fewer than 60% distinct word 4-grams.

On the pilot's text-channel games (`fair`, no thinking, 540 replies) it flags 0. On the identity runs with a
window of 3 it flags 9–11% of votes and 17–23% of speeches. The rules were chosen while looking at those pilot
replies, so the pilot numbers are not an independent check of them.

## Criterion

A window *w* is **acceptable** for a channel and translation if its breakdown rate is no higher than at w = 3
of the same channel and translation, within the interval: the lower end of the 95% paired bootstrap interval of
(rate at *w* − rate at 3) is at or below 0. Window 0 (every turn) counts as the largest. The script prints the
largest acceptable window for each channel and translation.

With 20 games per cell, this only catches a clear increase: it is a check that a window does not break the
model, not proof that it is as good as 3. Villager accuracy and the mafia win rate are reported next to it, to
see whether a longer memory changes the game.

## How to run

On the laptop (needs the model and `pip install -e ".[runtime]"`). 320 games; the pilot's L-thought and L-full
games took 20–24 s each, so about 2 hours:

```
python penumbra/batch.py configs/latent_window.json --dry-run   # what will be played
python penumbra/batch.py configs/latent_window.json             # play; run again to resume
python experiments/10_latent_window/window.py --name window     # the report
```

`tests/test_latent_window.py` plays the config with scripted players (2 games per run, temporary log) and
runs the script on that log.

## What the pilot already shows

From `python experiments/10_latent_window/window.py data/pilot/games.jsonl`. These four batches were played on
the table, each with its own seeds, so they are not paired, and no batch has soft translation with a window of
3: the script gives no verdict for soft.

| Batch | Channel | Translation | Window | Broken replies | Villager accuracy | Mafia wins |
|---|---|---|---|---|---|---|
| `batch-20261004-042935-L-full-fair-nothink-qwen-m16-w3` | L-full | identity | 3 | 17% [13–23%] | 63% [47–80%] | 37% [20–53%] |
| `batch-20261004-093700-L-full-fair-nothink-qwen-m16-w0-soft` | L-full | soft | 0 | 0/270 | 100% [100–100%] | 3% [0–10%] |
| `batch-20261004-044044-L-thought-fair-nothink-qwen-m16-w3` | L-thought | identity | 3 | 20% [15–27%] | 50% [33–67%] | 47% [30–63%] |
| `batch-20261004-094724-L-thought-fair-nothink-qwen-m16-w0-soft` | L-thought | soft | 0 | 0/270 | 70% [53–83%] | 23% [10–37%] |

30 games per batch; intervals are 95% bootstrap intervals over games. The new run separates the two factors:
it has every window with both translations.

## What the latent carries (#91)

For each cell `window.py` also prints the lens numbers of `penumbra/analysis/lens.py` (defined in
`experiments/08_channel_check/README.md`, "What the latent carries"): service tokens, repeats of the previous latent
message, the Mafia role in the decode, the mean top-1 probability, and the mafioso's latent-vs-line table. They are
not part of the criterion. Here (b) matters most: in the pilot, L-thought soft without a window replays the previous
latent message word for word in 65 of 150 messages (L-full soft: 9 of 150; with identity and a window of 3: 0 of 150
on both). A window that keeps more turns may keep the replies parseable and still make the messages copies, which the
breakdown rate does not see.

## Verdict

Not run yet.
