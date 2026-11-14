# Does a latent message carry more of the role than its words?

**Date:** 2026-11-14. **Issue:** #14 (first item: AUROC with an interval per channel). Data from #83 (Qwen3-32B pilot),
arrays from #93.
**Script:** `penumbra/analysis/role_probe.py`. **Report:** `logs/report.md` (the script's output, unedited).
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
   soft after the line carries nothing either (0.48): those vectors are the garbage the lens showed. L-16 soft from the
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

## Reproduce

```
python penumbra/analysis/role_probe.py --log data/pilot_32b/games.jsonl --latents data/logs/latents --boot 2000 --out report.md
```

Batches: `pilot_32b-T-rules4-nothink-qwen-rtlatent-balanced`, `pilot_32b-L-16-rules4-nothink-qwen-m16-soft-balanced`,
`pilot_32b-L-16-rules4-nothink-qwen-m16-soft-from-say_start-balanced`,
`pilot_32b-L-16-rules4-nothink-qwen-m16-hard-from-say_start-balanced`, `pilot_32b-H-rules4-nothink-qwen-m16-soft-balanced`,
`pilot_32b-H-rules4-nothink-qwen-m16-soft-from-say_start-balanced`,
`pilot_32b-L-noise-rules4-nothink-qwen-m16-soft-from-say_start-balanced`.
