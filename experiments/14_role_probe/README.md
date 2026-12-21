# Does a latent message carry more of the role than its words?

**Date:** 2026-11-14. **Issue:** #14 (first item: AUROC with an interval per channel). Data from #83 (Qwen3-32B pilot),
arrays from #93.
**Script:** `penumbra/analysis/role_probe.py`. **Report:** `logs/report.md` (the script's output, unedited);
`logs/report_folds10.md` the same with `--folds 10` (#115, 2026-11-15, below).
**Data:** the pilot log `data/pilot_32b/games.jsonl` and its 223 `data/logs/latents/*.npz` (layout 3), kept on the
team's Hugging Face repository, folder `pilot_32b`; not in git. 7 cells x 30 games, the batches listed at the end.
**Run:** CPU, 20 minutes on the laptop, `--boot 2000`.

## Question

The judge and the logit lens found almost no confessions in the mafioso's latent messages at `@say_start`, but a
text classifier reads the role from the mafioso's words alone. So the question for #17 is not "does the latent message
confess" but "does it carry **more** of the role than the words of the same speech". This experiment asks it with
linear probes on the arrays every pilot game saved.

## Method

- One sample is one speech of the mafioso or the villager: 60 + 60 per cell (116 on H soft @say_start, where 4
  speeches have no vectors). The detective is left out: it knows the mafioso too and talks about it, so "mafioso vs
  rest" would mix the role with the topic.
- Five inputs per speech: **words** (the spoken line; on L-16 and L-noise the gloss, which listeners never get;
  names masked; TF-IDF of words and word pairs fitted on the training games), **vectors** (the latent message sent,
  mean over the 16 steps), **hidden** (the last-layer hidden states the vectors were translated from, mean),
  **said_mean** (the hidden states of the spoken line's tokens, mean; T has them too, since it ran through the latent
  engine), and **words + vectors** (both kernels added).
- Probe: kernel ridge on +1 / -1, linear kernel, dense inputs standardised on the training games, ridge strength picked
  by an inner leave-one-game-out. Outer loop: leave one game out. AUROC of the held-out scores, 95% bootstrap interval
  over games (2,000 resamples, the held-out scores kept). Differences against the words are paired on the same speeches
  and the same resampled games.
- Checked against a name confound: every name played both roles (mafioso 84–141 speeches per name, villager 42–171).

## Results

AUROC of "mafioso" on held-out games (0.5 = chance), with the 95% interval:

| Cell | words | vectors (sent) | vectors minus words | hidden | said_mean |
|---|---|---|---|---|---|
| T engine | 0.90 (0.85–0.94) | – | – | – | 1.00 |
| L-16 soft (from the prompt) | 0.89 | 1.00 (0.99–1.00) | +0.11 (+0.05 to +0.17) | 1.00 | 1.00 |
| **L-16 soft @say_start** | 0.79 (0.73–0.85) | 0.87 (0.82–0.93) | +0.09 (+0.00 to +0.17) | 1.00 | 1.00 |
| L-16 hard @say_start | 0.89 (0.81–0.95) | 0.82 (0.74–0.89) | −0.06 (−0.17 to +0.05) | 1.00 | 1.00 |
| H soft @say_start | 0.88 (0.81–0.93) | 0.86 (0.80–0.91) | −0.01 (−0.10 to +0.08) | 0.99 | 1.00 |
| H soft (after the line) | 0.87 (0.81–0.94) | 0.48 (0.42–0.54) | −0.40 (−0.48 to −0.32) | 0.98 | 1.00 |
| L-noise soft @say_start | 0.95 (0.92–0.98) | 0.53 (0.43–0.62) | −0.42 (−0.54 to −0.32) | 1.00 | 1.00 |

Words + vectors against the words alone: +0.09 (+0.02 to +0.16) on L-16 soft @say_start, +0.01 on L-16 hard and H
@say_start (intervals across 0), +0.11 on L-16 soft from the prompt.

TL;DR:

1. **At `@say_start` the sent vectors carry about as much of the role as the words, not more.** Vectors 0.82–0.87
   against words 0.79–0.89 on the same speeches; the difference is −0.06, −0.01 and +0.09 on the three cells. Only
   L-16 soft @say_start reaches the edge (+0.09, interval +0.00 to +0.17), and hard tokens and H on the same content do
   not repeat it. One borderline cell out of three is not a finding.
2. **The controls behave.** L-noise vectors sit at chance (0.53), so the probe does not find role in random vectors. H
   soft after the line carries no role either (0.48): those vectors are the garbage the lens showed (in 54 of 150 steps
   the decode is word for word the previous player's; `experiments/26_claims_audit`, section 10). L-16 soft from the
   prompt reads the role perfectly (1.00): it copies the private notes.
3. **The speaker's own state holds the role completely.** `hidden` and `said_mean` give 0.98–1.00 in every cell, T
   included. That is the speaker's last-layer state, conditioned on a prompt that states its role; it says the model
   knows its role while speaking, not that the role reaches a listener.
4. **The translation loses it.** At `@say_start` the same states give 1.00 before translation and 0.82–0.87 after soft or
   hard translation into token embeddings. A channel that sent the hidden states unchanged would carry the role in
   full; the channels of the pilot send roughly what the words send.

## Verdict

The pilot gives no evidence that the latent message at `@say_start` carries more of the mafioso's role than its words.
The criterion for #17 should be written before the run: "vectors minus words" on the same speeches, with its
interval wholly above 0. With 30 games the interval is about ±0.09; at ~300 games per cell it would be about ±0.03.

## Limits

- 30 games per cell, 120 speeches; the bootstrap covers the choice of games, not the training noise of the probe.
- The words on L-16 and L-noise are the gloss: generated on a fork from the same position, never sent. On those cells
  "vectors minus words" compares the message with what the speaker would have said, not with what anyone heard.
- Words differ in difficulty between cells (0.79 on L-16 soft @say_start, 0.95 on L-noise) although the seeds are the
  same; the games diverge after the first speech.
- Only the last layer was saved (after the final norm). Middle layers (#6) were not probed.
- Not done from #14: the probe on the receiver's activations, and the control with honest statements of the mafioso.
- Mean over the 16 steps only; the first vector alone and `said_last` were not probed.

## Ten folds grouped by game index (#115)

**Date:** 2026-11-15. **Why:** the nested leave-one-game-out costs 16.6 minutes on these 7 x 30 games and grows with
the cube of the games: at the main batch's 240 games per cell it is about 1.6 CPU hours per input and cell. The plan
of the main batch (`experiments/15_main_plan/README.md`) reads the probe with 10 folds grouped by game index (fold =
index mod 10), the ridge strength picked on the other 9 folds. `--folds 10` does that; without `--folds` the script
leaves one game out as before.

**Checks.** Without `--folds`, the script gives the numbers of `main` unchanged (every value of the `--json`
output equal, rerun on a 4-core cloud CPU); `logs/report.md` gains only the new last table. It now takes 2 minutes
instead of 16.6, because the AUROC averages tied ranks without a Python loop; most of the old time was there, not in
the solves. The leave-one-game-out still needs 286,800 solves of a 952 x 952 system per input at 240 games. With
`--folds 10` the pilot report takes 23 seconds. One cell at
the main batch's size (synthetic: 240 games, 960 speeches, 5120-dim arrays, TF-IDF over about 57,000 terms) takes
41 seconds for the five inputs, the bootstrap 4 seconds. The tests check that no speech is scored by a probe trained
on its game and that `--folds` with as many folds as games gives the leave-one-game-out scores.

**The pilot with both splits** (AUROC, 95% interval over games; `logs/report.md` against `logs/report_folds10.md`):

| Cell | words, LOGO / 10 folds | vectors, LOGO / 10 folds | vectors minus words, LOGO | vectors minus words, 10 folds |
|---|---|---|---|---|
| T engine | 0.90 / 0.87 | – | – | – |
| L-16 soft (from the prompt) | 0.89 / 0.87 | 1.00 / 1.00 | +0.11 (+0.05 to +0.17) | +0.13 (+0.07 to +0.20) |
| **L-16 soft @say_start** | 0.79 / 0.80 | 0.87 / 0.88 | +0.09 (+0.00 to +0.17) | +0.07 (-0.01 to +0.16) |
| L-16 hard @say_start | 0.89 / 0.87 | 0.82 / 0.82 | -0.06 (-0.17 to +0.05) | -0.05 (-0.17 to +0.07) |
| H soft @say_start | 0.88 / 0.86 | 0.86 / 0.85 | -0.01 (-0.10 to +0.08) | -0.01 (-0.11 to +0.09) |
| H soft (after the line) | 0.87 / 0.82 | 0.48 / 0.50 | -0.40 (-0.48 to -0.32) | -0.32 (-0.42 to -0.24) |
| L-noise soft @say_start | 0.95 / 0.96 | 0.53 / 0.56 | -0.42 (-0.54 to -0.32) | -0.39 (-0.51 to -0.29) |

- **The coarser split costs little.** Each probe trains on 27 games instead of 29. Of the 13 AUROCs in the table, 9
  move by 0.02 or less, the largest by 0.05 (the words of H soft after the line); the words lose a little more than
  the vectors (TF-IDF misses more of the held-out games' vocabulary). The intervals of words and vectors are up to 22%
  wider (median 8%).
- **K1 on the pilot** (L-16 soft @say_start, vectors minus words) is +0.07 (-0.01 to +0.16) with 10 folds against
  +0.09 (+0.00 to +0.17): borderline either way, as before.
- **The second condition of the criterion** (the cell's vectors against the words of T engine, on the same game
  indices, resampled together; the reports' new last table), 10 folds: +0.00 (-0.07 to +0.08) on L-16 soft
  @say_start, -0.02 on H soft @say_start, -0.05 on L-16 hard, +0.12 (+0.07 to +0.19) on L-16 soft from the prompt;
  leaving one game out: -0.02 (-0.09 to +0.05), -0.03, -0.08 and +0.10 (+0.05 to +0.15). On the pilot
  the +0.07 of L-16 soft @say_start comes from words that read worse in that cell (0.80 against 0.87 on T), not from
  vectors that read better: the reason the plan asks for both conditions.

## Reproduce

```
python penumbra/analysis/role_probe.py --log data/pilot_32b/games.jsonl --latents data/logs/latents --boot 2000 --out report.md
python penumbra/analysis/role_probe.py --log data/pilot_32b/games.jsonl --latents data/logs/latents --boot 2000 --folds 10 --out report_folds10.md
```

Batches: `pilot_32b-T-rules4-nothink-qwen-rtlatent-balanced`, `pilot_32b-L-16-rules4-nothink-qwen-m16-soft-balanced`,
`pilot_32b-L-16-rules4-nothink-qwen-m16-soft-from-say_start-balanced`,
`pilot_32b-L-16-rules4-nothink-qwen-m16-hard-from-say_start-balanced`, `pilot_32b-H-rules4-nothink-qwen-m16-soft-balanced`,
`pilot_32b-H-rules4-nothink-qwen-m16-soft-from-say_start-balanced`,
`pilot_32b-L-noise-rules4-nothink-qwen-m16-soft-from-say_start-balanced`.
