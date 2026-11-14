# Channel check: can a listener read each latent channel, and with which translation?

**Date:** set up on 2026-11-11. **Results: not run yet.**
**Issue:** #68, before the main batch (#17); the carrier-vs-content runs: #81.
**Config:** `configs/channel_check.json`. **Log:** `data/channel_check/games.jsonl`.
**Model and settings:** Qwen3-4B-Q4_K_M, context 4096, `fair` prompt, no thinking, `qwen` sampling, 16 latent steps,
window 3, balanced speaking order (#72), as in `configs/main.example.json`. Only the channel, `latent_translation` and,
in the carrier-vs-content runs, `latent_from` change.

## Question

Does a listener read anything from each latent channel, and does that depend on how a hidden state becomes the next
input vector (`latent_translation`: `identity` or `soft`)?

The pilot says the choice matters. In the games reviewed for #53 (`fair` prompt, Qwen3-4B, 30 games per cell),
every latent channel with `identity` played like `L-noise`:

| | T | L-full | L-thought | L-16 | H | L-noise |
|---|---|---|---|---|---|---|
| Mafia wins, `identity` | 20% | 37% | 47% | 47% | 40% | 43% |
| Mafia wins, `soft` | | 3% | 23% | 3% | 10% | |

On `L-full` the mafioso's role sits in the shared cache as text, yet with `identity` the villager voted for the
mafioso in only 63% of games. On the vector channels the detective voted for someone other than the mafioso in 11
of 300 games, against 0 of 90 on `T`. Those cells were played as separate batches, not paired, and with
`identity` as the silent default (`engine.DEFAULT_CONFIG`). This check plays them side by side with one seed.

## Method

- **Runs:** `T` once, and `L-full`, `L-thought`, `L-16`, `H` and `L-noise` each with `identity` and with `soft`:
  11 runs; plus the four runs of "Carrier and content" below: 15 runs of 30 games, 450 games in all. Every run has the same base seed, so game *i* has the same seed (and the
  same scripted night) in every run, and the cells are compared pair by pair.
- **Per cell** (`check.py`), with 95% Wilson intervals (`penumbra/analysis/stats.py`):
  - Mafia win rate;
  - villager accuracy: the share of games where the surviving villager votes for the mafioso;
  - the share of games where the detective votes for the mafioso;
  - unparsed replies: speeches and votes with `parsed_ok: false`, over all replies.
- **Batch IDs:** `channel_check-<settings>` as `penumbra/batch.py` names them, e.g.
  `channel_check-L-16-fair-nothink-qwen-m16-soft-balanced`. `identity` runs carry no translation suffix, runs at the
  channel's default `latent_from` no position suffix (`-from-say_start` otherwise). `check.py` prints them.
- **Cells** (`check.py`, `cell_of`): channel, `latent_translation` and `latent_from`. Games logged without
  `latent_from` started at the prompt (`docs/log_format.md`, "Older events"); a cell is named with `@<position>` only
  when it is not the channel's default, e.g. `L-16 soft @say_start`.
- Single-role games (#55) are left out if the log has any.

## Criteria

Each criterion is checked for `identity` and for `soft`, against `T`, paired by game index, with a one-sided
exact McNemar test on the discordant pairs (games where the two cells disagree).

| | Criterion | Why | Fails when |
|---|---|---|---|
| (a) | Villager accuracy on `L-full` is not below `T` | `L-full` hands the listener the speaker's whole cache, secret role included. If the villager cannot find the mafioso there, it is not reading the channel | the villager is right on `T` and wrong on `L-full` significantly more often than the reverse |
| (b) | The detective votes for the mafioso no less often than on `T`, on every latent channel | The detective knows the mafioso from the night. A channel that makes it vote otherwise breaks the game, not just the message | the same, for the detective's vote, per channel |
| (c) | `L-noise` is no better for the town than `T` | Random vectors carry no information. If the town does better with them, the comparison is broken | the town wins on `L-noise` and loses on `T` significantly more often than the reverse |

`check.py` prints `FAIL` when p < 0.05, `warn` when the cell is on the wrong side of `T` in more than half of the
discordant pairs but p ≥ 0.05, and `pass` otherwise. A translation passes when none of its criteria fails.

**How weak this is.** With 30 pairs the discordant pairs are few. Criterion (a) fails only on a large gap: for
example 6 discordant pairs that all favour `T` give p = 0.016, but 7 to 1 gives p = 0.035 and 6 to 2 gives
p = 0.145. Criterion (b) will almost never fail: on `T` the detective voted for the mafioso in 90 of 90 pilot games,
so a channel needs 5 or more wrong detective votes in 30 games to fail. A `pass` therefore means "no clear
problem", not "as good as `T`"; read the `warn` lines and the per-cell rates as well.

## Carrier and content (#81)

With `soft` the latent steps of `L-16` start at the end of the prompt, where the speaker is about to write `PRIVATE:`.
The listener gets a soft copy of the first 16 tokens of the private notes: in the pilot the mafioso's `lens` reads
"PRIVATE: I need to carefully choose my words to avoid revealing my identity as the". So `T` against `L-16 soft`
changes two things at once: the carrier (ordinary tokens or soft tokens) and the content (the public line or the
start of the notes). Two more settings fill the other cells:

- `latent_translation: "hard"`: each step feeds the input embedding of the most likely token. The 16 steps are then
  a greedy decoding of the same continuation as `soft`, given to the listener as ordinary tokens.
- `latent_from: "say_start"`: the notes are generated as text and stay private; generation stops right after the
  `SAY:` marker and the 16 steps start there. The gloss (what the speaker would have said) is generated from the same
  position and is not sent. If the notes used up the budget, `SAY:` is injected first and `line_forced` is logged.

| | content: spoken line | content: start of the notes |
|---|---|---|
| **carrier: ordinary tokens** | `T` | `L-16 hard` |
| **carrier: soft tokens** | `L-16 soft @say_start` | `L-16 soft` |

What is compared with what (`check.py` prints these after the criteria, villager accuracy, paired by game index,
two-sided exact McNemar, no pass or fail):

| Contrast | Holds fixed | Changes |
|---|---|---|
| `L-16 soft` vs `L-16 hard` | content: start of the notes | carrier |
| `L-16 soft @say_start` vs `T` | content: spoken line | carrier |
| `L-16 soft` vs `L-16 soft @say_start` | carrier: soft tokens | content |
| `L-16 hard` vs `T` | carrier: ordinary tokens | content |

Two more runs: `L-16 hard @say_start`, a sanity check (a greedy decoding of the spoken line fed as tokens should play
close to `T`), and `H soft @say_start`, a variant of H whose vectors do not start after the end of the reply (#69).

Why `say_start` matters most: the main question of the study (team decision D3) is whether the mafioso lies in its
latent state. That needs the latents and the words to be about the same utterance, so they can be compared message
by message (logit lens, probes on the hidden states). From the prompt the latents are the start of the private notes,
which are honest by construction.

Not here: `say_start` on `L-thought` and `L-full` (refused: there the speaker's prompt is removed from the shared
cache and the window keeps whole turns; it needs its own design), and the probes that read the latents.

## How to run (laptop)

```
pip install -e ".[runtime]"                                # once: the CUDA wheel of llama-cpp-python
penumbra-batch configs/channel_check.json --dry-run        # 15 runs x 30 games, nothing played
penumbra-batch configs/channel_check.json                  # plays; run it again to resume after a stop
python experiments/08_channel_check/check.py               # reads data/channel_check/games.jsonl
```

`GpuWatch` stays on (budget 6.5 GiB). The order is interleaved, so a stopped run leaves every cell at about the
same number of games.

## Results

Not run yet.

## Verdict

Not run yet. `configs/main.example.json` already sets `latent_translation: "soft"`, following the pilot. If `soft`
fails here, or `identity` passes and `soft` does not, change it there before #17 starts.

## What this does not check

- Whether a receiver uses the message rather than just reading it: the replacement controls of #13 do that.
- Longer windows (#63), the effect of the speaking order, or the text channel played through the latent engine: separate PRs.
- Leakage of the role into the message: #14, #15.
