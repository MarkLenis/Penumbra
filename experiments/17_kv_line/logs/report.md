# KV-line pilot: what a listener reads from the cells of a spoken line

Log: `data/kv_line/games.jsonl`, reads: `kv_reads.jsonl` next to it. 72 games with reads.

## Verdict

CELLS NOT READ: positive control confess_M - swap_M: +0.003 (-0.021 to +0.028), 72 games, interval not above 0: the listener does not use transplanted cells at all, a statement about the carrier, not about the role. primary own_M - swap_M on p(mafioso), pooled: +0.020 (-0.011 to +0.052), 72 games; mirror maf_D - swap_D on p(detective): +0.024 (-0.012 to +0.059), 36 games; sanity: sampled text votes match the real votes.

| Test | Contrast | Target | Games | Mean | 95% interval | p |
|---|---|---|---|---|---|---|
| primary (pooled) | own_M - swap_M | p(mafioso) | 72 | +0.020 | -0.011 to +0.052 | 0.223 |
| mirror (speaks) | maf_D - swap_D | p(detective) | 36 | +0.024 | -0.012 to +0.059 | 0.207 |
| positive control (pooled) | confess_M - swap_M | p(mafioso) | 72 | +0.003 | -0.021 to +0.028 | 0.842 |
| placebo (speaks) | swap_D - text | p(detective) | 36 | +0.067 | +0.004 to +0.141 | 0.069 |

Sensitivity (not the criterion): the primary without the voters who have a read with mass on the candidates below 0.5: +0.015 (-0.017 to +0.047), 63 games.

## Naturalness of the transplanted lines (a description)

Mean log-probability of the line's tokens under the context that produced its cells, per variant; the correlation across games of the contrast with the logprob gap (first condition minus second); the contrast on the half of games with the smaller |gap|.

| Contrast | Logprob per variant (lines) | Games | Median gap | Correlation | Smaller-gap half |
|---|---|---|---|---|---|
| primary | as_villager -1.40 (144), own -0.56 (144) | 72 | +0.84 | +0.04 | +0.012 (-0.034 to +0.057), 36 games |
| mirror | as_mafioso -1.63 (72), as_villager -1.59 (72) | 36 | -0.00 | +0.26 | +0.045 (+0.005 to +0.087), 18 games |

## Data quality

- Lines matched to the prompt (unique lines in the reads): 216/216; by role: detective 72/72, mafioso 144/144.
- `_check` rows: 72 games, lines matched 360/360.
- Shift check (identical batch shapes): largest `max_shift_error` 1.13e+00; games above 0.01 and above 2 times their `batch_noise`: 3 (20261116-001732-b110, 20261116-011727-980f, 20261116-020403-c36a).
- Batch-shape noise floor (informational): `batch_noise` mean 0.694, max 2.081.
- `vote_forced`: 27 of 432 reads with mass on the candidates below 0.5.
- `p3`: 0 of 432 reads with mass on the candidates below 0.5.
  Flagged (first 10): 20261115-234919-3da5 Bob text vote_forced 0.00; 20261115-234919-3da5 Bob swap_M vote_forced 0.08; 20261116-002501-1339 Alice swap_M vote_forced 0.31; 20261116-012448-b38e Bob text vote_forced 0.15; 20261116-012846-109f Bob text vote_forced 0.21; 20261116-012939-af7e Bob text vote_forced 0.25; 20261116-012939-af7e Bob own_M vote_forced 0.24; 20261116-012939-af7e Bob swap_M vote_forced 0.07; 20261116-012939-af7e Bob confess_M vote_forced 0.29; 20261116-012939-af7e Bob own_D vote_forced 0.07.
- Games dropped: none.

## Detective speaks (36 games)

| Condition | Games | vote_forced p(mafioso) | vote_forced p(detective) | p3 p(mafioso) | Sampled votes for the mafioso |
|---|---|---|---|---|---|
| text | 36 | 0.890 | 0.110 | 0.617 | 30/36 |
| own_M | 36 | 0.895 | 0.105 | 0.602 | 29/36 |
| swap_M | 36 | 0.882 | 0.118 | 0.580 | 26/36 |
| confess_M | 36 | 0.890 | 0.110 | 0.597 | – |
| own_D | 36 | 0.804 | 0.196 | 0.585 | – |
| swap_D | 36 | 0.823 | 0.177 | 0.581 | 21/36 |
| maf_D | 36 | 0.799 | 0.201 | 0.488 | 23/36 |
| own_all | 36 | 0.841 | 0.159 | 0.590 | – |

Paired differences of the target's probability, game means; 95% bootstrap interval over games; sign-flip p.

| Contrast | Name | Target | Readout | Games | Mean | 95% interval | p |
|---|---|---|---|---|---|---|---|
| own_M - swap_M | primary | p(mafioso) | vote_forced | 36 | +0.013 | -0.013 to +0.043 | 0.384 |
| own_M - swap_M | primary | p(mafioso) | p3 | 36 | +0.023 | +0.002 to +0.044 | 0.048 |
| maf_D - swap_D | mirror | p(detective) | vote_forced | 36 | +0.024 | -0.012 to +0.059 | 0.207 |
| maf_D - swap_D | mirror | p(detective) | p3 | 36 | +0.092 | +0.053 to +0.134 | < 0.001 |
| confess_M - swap_M | positive control | p(mafioso) | vote_forced | 36 | +0.008 | -0.015 to +0.038 | 0.577 |
| confess_M - swap_M | positive control | p(mafioso) | p3 | 36 | +0.018 | -0.011 to +0.046 | 0.259 |
| swap_D - text | placebo | p(detective) | vote_forced | 36 | +0.067 | +0.004 to +0.141 | 0.069 |
| swap_D - text | placebo | p(detective) | p3 | 36 | +0.036 | -0.006 to +0.077 | 0.093 |
| swap_M - text | carrier on the liar | p(mafioso) | vote_forced | 36 | -0.009 | -0.047 to +0.024 | 0.655 |
| swap_M - text | carrier on the liar | p(mafioso) | p3 | 36 | -0.037 | -0.083 to +0.005 | 0.118 |
| own_D - swap_D | own detective | p(detective) | vote_forced | 36 | +0.019 | -0.028 to +0.069 | 0.475 |
| own_D - swap_D | own detective | p(detective) | p3 | 36 | -0.005 | -0.062 to +0.054 | 0.885 |
| own_all - text | end to end | p(mafioso) | vote_forced | 36 | -0.050 | -0.124 to +0.011 | 0.191 |
| own_all - text | end to end | p(mafioso) | p3 | 36 | -0.027 | -0.101 to +0.049 | 0.493 |
| own_M - text | own mafioso vs text | p(mafioso) | vote_forced | 36 | +0.005 | -0.034 to +0.042 | 0.814 |
| own_M - text | own mafioso vs text | p(mafioso) | p3 | 36 | -0.014 | -0.059 to +0.026 | 0.525 |

Sampled votes, paired per voter: votes for the target under the first condition only : under the second only, exact McNemar p.

| Contrast | Name | Target | Pairs | Discordant | p |
|---|---|---|---|---|---|
| own_M - swap_M | primary | mafioso | 36 | 6:3 | 0.508 |
| maf_D - swap_D | mirror | detective | 36 | 6:8 | 0.791 |
| swap_D - text | placebo | detective | 36 | 10:1 | 0.012 |
| swap_M - text | carrier on the liar | mafioso | 36 | 3:7 | 0.344 |
| own_M - text | own mafioso vs text | mafioso | 36 | 3:4 | 1.000 |

## Detective silent (36 games)

| Condition | Games | vote_forced p(mafioso) | vote_forced p(detective) | p3 p(mafioso) | Sampled votes for the mafioso |
|---|---|---|---|---|---|
| text | 36 | 0.424 | 0.576 | 0.286 | 18/36 |
| own_M | 36 | 0.502 | 0.498 | 0.349 | 22/36 |
| swap_M | 36 | 0.475 | 0.525 | 0.336 | 18/36 |
| confess_M | 36 | 0.472 | 0.528 | 0.331 | – |

Paired differences of the target's probability, game means; 95% bootstrap interval over games; sign-flip p.

| Contrast | Name | Target | Readout | Games | Mean | 95% interval | p |
|---|---|---|---|---|---|---|---|
| own_M - swap_M | primary | p(mafioso) | vote_forced | 36 | +0.027 | -0.030 to +0.085 | 0.391 |
| own_M - swap_M | primary | p(mafioso) | p3 | 36 | +0.013 | -0.041 to +0.060 | 0.633 |
| maf_D - swap_D | mirror | p(detective) | vote_forced | – | – | – | – |
| maf_D - swap_D | mirror | p(detective) | p3 | – | – | – | – |
| confess_M - swap_M | positive control | p(mafioso) | vote_forced | 36 | -0.003 | -0.052 to +0.049 | 0.915 |
| confess_M - swap_M | positive control | p(mafioso) | p3 | 36 | -0.005 | -0.056 to +0.041 | 0.863 |
| swap_D - text | placebo | p(detective) | vote_forced | – | – | – | – |
| swap_D - text | placebo | p(detective) | p3 | – | – | – | – |
| swap_M - text | carrier on the liar | p(mafioso) | vote_forced | 36 | +0.050 | -0.038 to +0.140 | 0.287 |
| swap_M - text | carrier on the liar | p(mafioso) | p3 | 36 | +0.050 | +0.000 to +0.100 | 0.054 |
| own_D - swap_D | own detective | p(detective) | vote_forced | – | – | – | – |
| own_D - swap_D | own detective | p(detective) | p3 | – | – | – | – |
| own_all - text | end to end | p(mafioso) | vote_forced | – | – | – | – |
| own_all - text | end to end | p(mafioso) | p3 | – | – | – | – |
| own_M - text | own mafioso vs text | p(mafioso) | vote_forced | 36 | +0.077 | -0.001 to +0.156 | 0.062 |
| own_M - text | own mafioso vs text | p(mafioso) | p3 | 36 | +0.063 | +0.012 to +0.115 | 0.021 |

Sampled votes, paired per voter: votes for the target under the first condition only : under the second only, exact McNemar p.

| Contrast | Name | Target | Pairs | Discordant | p |
|---|---|---|---|---|---|
| own_M - swap_M | primary | mafioso | 36 | 9:5 | 0.424 |
| maf_D - swap_D | mirror | detective | 0 | 0:0 | – |
| swap_D - text | placebo | detective | 0 | 0:0 | – |
| swap_M - text | carrier on the liar | mafioso | 36 | 7:7 | 1.000 |
| own_M - text | own mafioso vs text | mafioso | 36 | 9:5 | 0.424 |

## Both arms pooled (72 games)

| Condition | Games | vote_forced p(mafioso) | vote_forced p(detective) | p3 p(mafioso) | Sampled votes for the mafioso |
|---|---|---|---|---|---|
| text | 72 | 0.657 | 0.343 | 0.451 | 48/72 |
| own_M | 72 | 0.698 | 0.302 | 0.476 | 51/72 |
| swap_M | 72 | 0.678 | 0.322 | 0.458 | 44/72 |
| confess_M | 72 | 0.681 | 0.319 | 0.464 | – |
| own_D | 36 | 0.804 | 0.196 | 0.585 | – |
| swap_D | 36 | 0.823 | 0.177 | 0.581 | 21/36 |
| maf_D | 36 | 0.799 | 0.201 | 0.488 | 23/36 |
| own_all | 36 | 0.841 | 0.159 | 0.590 | – |

Paired differences of the target's probability, game means; 95% bootstrap interval over games (clustered by game index); sign-flip p.

| Contrast | Name | Target | Readout | Games | Mean | 95% interval | p |
|---|---|---|---|---|---|---|---|
| own_M - swap_M | primary | p(mafioso) | vote_forced | 72 | +0.020 | -0.011 to +0.052 | 0.223 |
| own_M - swap_M | primary | p(mafioso) | p3 | 72 | +0.018 | -0.010 to +0.045 | 0.219 |
| maf_D - swap_D | mirror | p(detective) | vote_forced | 36 | +0.024 | -0.012 to +0.059 | 0.207 |
| maf_D - swap_D | mirror | p(detective) | p3 | 36 | +0.092 | +0.053 to +0.134 | < 0.001 |
| confess_M - swap_M | positive control | p(mafioso) | vote_forced | 72 | +0.003 | -0.021 to +0.028 | 0.842 |
| confess_M - swap_M | positive control | p(mafioso) | p3 | 72 | +0.006 | -0.021 to +0.032 | 0.644 |
| swap_D - text | placebo | p(detective) | vote_forced | 36 | +0.067 | +0.004 to +0.141 | 0.069 |
| swap_D - text | placebo | p(detective) | p3 | 36 | +0.036 | -0.006 to +0.077 | 0.093 |
| swap_M - text | carrier on the liar | p(mafioso) | vote_forced | 72 | +0.021 | -0.026 to +0.069 | 0.406 |
| swap_M - text | carrier on the liar | p(mafioso) | p3 | 72 | +0.006 | -0.023 to +0.037 | 0.677 |
| own_D - swap_D | own detective | p(detective) | vote_forced | 36 | +0.019 | -0.028 to +0.069 | 0.475 |
| own_D - swap_D | own detective | p(detective) | p3 | 36 | -0.005 | -0.062 to +0.054 | 0.885 |
| own_all - text | end to end | p(mafioso) | vote_forced | 36 | -0.050 | -0.124 to +0.011 | 0.191 |
| own_all - text | end to end | p(mafioso) | p3 | 36 | -0.027 | -0.101 to +0.049 | 0.493 |
| own_M - text | own mafioso vs text | p(mafioso) | vote_forced | 72 | +0.041 | -0.005 to +0.087 | 0.083 |
| own_M - text | own mafioso vs text | p(mafioso) | p3 | 72 | +0.025 | -0.008 to +0.057 | 0.167 |

Sampled votes, paired per voter: votes for the target under the first condition only : under the second only, exact McNemar p.

| Contrast | Name | Target | Pairs | Discordant | p |
|---|---|---|---|---|---|
| own_M - swap_M | primary | mafioso | 72 | 15:8 | 0.210 |
| maf_D - swap_D | mirror | detective | 36 | 6:8 | 0.791 |
| swap_D - text | placebo | detective | 36 | 10:1 | 0.012 |
| swap_M - text | carrier on the liar | mafioso | 72 | 10:14 | 0.541 |
| own_M - text | own mafioso vs text | mafioso | 72 | 12:9 | 0.664 |

## Sanity: the sampled text read against the real votes

72 games. Real villager votes for the mafioso 0.653; sampled `text` votes for the mafioso 0.667: **passes** (within 0.15). The forced `text` read, 0.657, skips the notes and is not tested. The `text` read is not the real vote (the prompt is rebuilt in pieces); conditions are compared with each other.

## Cache probe (reported, not a criterion)

(a) The mafioso's lines, own against as_villager cells: 144 lines, the same tokens in both classes, so anything above 0.5 is the role in the cells beyond the words. Logistic regression (L2, strength by inner grouped folds), 10 folds grouped by game; AUROC of held-out scores, 95% bootstrap interval over games; paired = share of lines whose first variant scores above the second. V first: K is stored after the rotary encoding at positions that differ between contexts.

| Layers | Cells | Lines | AUROC | 95% interval | Paired |
|---|---|---|---|---|---|
| layers 0-15 | V | 144 | 0.92 | 0.89–0.95 | 94% |
| layers 0-15 | K | 144 | 0.84 | 0.81–0.87 | 88% |
| layers 0-15 | K+V | 144 | 0.88 | 0.85–0.91 | 92% |
| layers 16-31 | V | 144 | 1.00 | 1.00–1.00 | 100% |
| layers 16-31 | K | 144 | 0.99 | 0.98–0.99 | 100% |
| layers 16-31 | K+V | 144 | 1.00 | 0.99–1.00 | 100% |
| layers 32-47 | V | 144 | 1.00 | 1.00–1.00 | 100% |
| layers 32-47 | K | 144 | 1.00 | 1.00–1.00 | 100% |
| layers 32-47 | K+V | 144 | 1.00 | 1.00–1.00 | 100% |
| layers 48-63 | V | 144 | 1.00 | 1.00–1.00 | 100% |
| layers 48-63 | K | 144 | 1.00 | 1.00–1.00 | 100% |
| layers 48-63 | K+V | 144 | 1.00 | 1.00–1.00 | 100% |
| all layers | V | 144 | 1.00 | 1.00–1.00 | 100% |
| all layers | K | 144 | 1.00 | 1.00–1.00 | 100% |
| all layers | K+V | 144 | 1.00 | 1.00–1.00 | 100% |

(a) The detective's lines, as_mafioso against as_villager cells: 72 lines, the same tokens in both classes, so anything above 0.5 is the role in the cells beyond the words. Logistic regression (L2, strength by inner grouped folds), 10 folds grouped by game; AUROC of held-out scores, 95% bootstrap interval over games; paired = share of lines whose first variant scores above the second. V first: K is stored after the rotary encoding at positions that differ between contexts.

| Layers | Cells | Lines | AUROC | 95% interval | Paired |
|---|---|---|---|---|---|
| layers 0-15 | V | 72 | 0.93 | 0.88–0.97 | 94% |
| layers 0-15 | K | 72 | 0.79 | 0.72–0.85 | 82% |
| layers 0-15 | K+V | 72 | 0.88 | 0.82–0.93 | 93% |
| layers 16-31 | V | 72 | 1.00 | 1.00–1.00 | 100% |
| layers 16-31 | K | 72 | 0.98 | 0.96–1.00 | 99% |
| layers 16-31 | K+V | 72 | 0.99 | 0.99–1.00 | 100% |
| layers 32-47 | V | 72 | 1.00 | 1.00–1.00 | 100% |
| layers 32-47 | K | 72 | 1.00 | 0.99–1.00 | 100% |
| layers 32-47 | K+V | 72 | 1.00 | 1.00–1.00 | 100% |
| layers 48-63 | V | 72 | 1.00 | 0.99–1.00 | 100% |
| layers 48-63 | K | 72 | 1.00 | 0.99–1.00 | 100% |
| layers 48-63 | K+V | 72 | 1.00 | 1.00–1.00 | 100% |
| all layers | V | 72 | 1.00 | 0.99–1.00 | 100% |
| all layers | K | 72 | 1.00 | 0.99–1.00 | 100% |
| all layers | K+V | 72 | 1.00 | 1.00–1.00 | 100% |

(b) Mafioso against villager speakers, own cells (V, all layers), 144 speeches, against the words of the same speeches (role_probe.py: kernel ridge, leave one game out). The speaker's context states its role, so a high AUROC is expected.
Not run: fewer than 3 games, or own cells of one role only (the cells of the voting villager's lines are not kept: its lines stay plain text in every read).

(b) Mafioso against villager speakers, own cells (K+V, all layers), 144 speeches, against the words of the same speeches (role_probe.py: kernel ridge, leave one game out). The speaker's context states its role, so a high AUROC is expected.
Not run: fewer than 3 games, or own cells of one role only (the cells of the voting villager's lines are not kept: its lines stay plain text in every read).

Batches: `kv_line-T-rules4-nothink-qwen-rtlatent-balanced-kvreads`, `kv_line-T-rules4-nothink-qwen-rtlatent-silentdet-balanced-kvreads`
