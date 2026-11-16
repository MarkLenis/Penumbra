# KV-line pilot: what a listener reads from the cells of a spoken line

Log: `data/kv_line/games.jsonl`, reads: `kv_reads.jsonl` next to it. 24 games with reads.

## Verdict

NOT READABLE: 24 games reach the primary contrast, fewer than the 54 fixed before the run.

| Test | Contrast | Target | Games | Mean | 95% interval | p |
|---|---|---|---|---|---|---|
| primary (pooled) | own_M - swap_M | p(mafioso) | 24 | +0.074 | +0.026 to +0.129 | 0.020 |
| mirror (speaks) | maf_D - swap_D | p(detective) | 12 | +0.051 | -0.005 to +0.111 | 0.122 |
| positive control (pooled) | confess_M - swap_M | p(mafioso) | 24 | +0.036 | -0.008 to +0.093 | 0.226 |
| placebo (speaks) | swap_D - text | p(detective) | 12 | +0.070 | +0.000 to +0.169 | 0.133 |

Sensitivity (not the criterion): the primary without the voters who have a read with mass on the candidates below 0.5: +0.079 (+0.027 to +0.136), 22 games.

## Naturalness of the transplanted lines (a description)

Mean log-probability of the line's tokens under the context that produced its cells, per variant; the correlation across games of the contrast with the logprob gap (first condition minus second); the contrast on the half of games with the smaller |gap|.

| Contrast | Logprob per variant (lines) | Games | Median gap | Correlation | Smaller-gap half |
|---|---|---|---|---|---|
| primary | as_villager -1.35 (48), own -0.54 (48) | 24 | +0.78 | +0.24 | +0.057 (+0.001 to +0.141), 12 games |
| mirror | as_mafioso -1.60 (24), as_villager -1.49 (24) | 12 | -0.12 | -0.08 | +0.053 (-0.042 to +0.137), 6 games |

## Data quality

- Lines matched to the prompt (unique lines in the reads): 72/72; by role: detective 24/24, mafioso 48/48.
- `_check` rows: 24 games, lines matched 120/120.
- Shift check (identical batch shapes): largest `max_shift_error` 1.11e+00; games above 0.01 and above 2 times their `batch_noise`: 1 (20261116-001732-b110).
- Batch-shape noise floor (informational): `batch_noise` mean 0.770, max 2.081.
- `vote_forced`: 3 of 144 reads with mass on the candidates below 0.5.
- `p3`: 0 of 144 reads with mass on the candidates below 0.5.
  Flagged (first 10): 20261115-234919-3da5 Bob text vote_forced 0.00; 20261115-234919-3da5 Bob swap_M vote_forced 0.08; 20261116-002501-1339 Alice swap_M vote_forced 0.31.
- Games dropped: none.

## Detective speaks (12 games)

| Condition | Games | vote_forced p(mafioso) | vote_forced p(detective) | p3 p(mafioso) | Sampled votes for the mafioso |
|---|---|---|---|---|---|
| text | 12 | 0.970 | 0.030 | 0.696 | 11/12 |
| own_M | 12 | 0.968 | 0.032 | 0.689 | 11/12 |
| swap_M | 12 | 0.923 | 0.077 | 0.685 | 9/12 |
| confess_M | 12 | 0.946 | 0.054 | 0.690 | – |
| own_D | 12 | 0.864 | 0.136 | 0.727 | – |
| swap_D | 12 | 0.901 | 0.099 | 0.671 | 9/12 |
| maf_D | 12 | 0.850 | 0.150 | 0.525 | 8/12 |
| own_all | 12 | 0.922 | 0.078 | 0.727 | – |

Paired differences of the target's probability, game means; 95% bootstrap interval over games; sign-flip p.

| Contrast | Name | Target | Readout | Games | Mean | 95% interval | p |
|---|---|---|---|---|---|---|---|
| own_M - swap_M | primary | p(mafioso) | vote_forced | 12 | +0.046 | -0.000 to +0.099 | 0.191 |
| own_M - swap_M | primary | p(mafioso) | p3 | 12 | +0.004 | -0.022 to +0.032 | 0.793 |
| maf_D - swap_D | mirror | p(detective) | vote_forced | 12 | +0.051 | -0.005 to +0.111 | 0.122 |
| maf_D - swap_D | mirror | p(detective) | p3 | 12 | +0.146 | +0.074 to +0.238 | < 0.001 |
| confess_M - swap_M | positive control | p(mafioso) | vote_forced | 12 | +0.024 | -0.013 to +0.075 | 0.497 |
| confess_M - swap_M | positive control | p(mafioso) | p3 | 12 | +0.004 | -0.045 to +0.058 | 0.883 |
| swap_D - text | placebo | p(detective) | vote_forced | 12 | +0.070 | +0.000 to +0.169 | 0.133 |
| swap_D - text | placebo | p(detective) | p3 | 12 | +0.026 | -0.045 to +0.091 | 0.497 |
| swap_M - text | carrier on the liar | p(mafioso) | vote_forced | 12 | -0.048 | -0.125 to -0.002 | 0.118 |
| swap_M - text | carrier on the liar | p(mafioso) | p3 | 12 | -0.011 | -0.052 to +0.026 | 0.623 |
| own_D - swap_D | own detective | p(detective) | vote_forced | 12 | +0.037 | -0.053 to +0.160 | 0.652 |
| own_D - swap_D | own detective | p(detective) | p3 | 12 | -0.056 | -0.118 to +0.008 | 0.123 |
| own_all - text | end to end | p(mafioso) | vote_forced | 12 | -0.049 | -0.141 to +0.003 | 0.295 |
| own_all - text | end to end | p(mafioso) | p3 | 12 | +0.030 | -0.034 to +0.107 | 0.462 |
| own_M - text | own mafioso vs text | p(mafioso) | vote_forced | 12 | -0.002 | -0.041 to +0.030 | 0.838 |
| own_M - text | own mafioso vs text | p(mafioso) | p3 | 12 | -0.007 | -0.054 to +0.034 | 0.776 |

Sampled votes, paired per voter: votes for the target under the first condition only : under the second only, exact McNemar p.

| Contrast | Name | Target | Pairs | Discordant | p |
|---|---|---|---|---|---|
| own_M - swap_M | primary | mafioso | 12 | 3:1 | 0.625 |
| maf_D - swap_D | mirror | detective | 12 | 3:2 | 1.000 |
| swap_D - text | placebo | detective | 12 | 3:1 | 0.625 |
| swap_M - text | carrier on the liar | mafioso | 12 | 0:2 | 0.500 |
| own_M - text | own mafioso vs text | mafioso | 12 | 1:1 | 1.000 |

## Detective silent (12 games)

| Condition | Games | vote_forced p(mafioso) | vote_forced p(detective) | p3 p(mafioso) | Sampled votes for the mafioso |
|---|---|---|---|---|---|
| text | 12 | 0.431 | 0.569 | 0.328 | 6/12 |
| own_M | 12 | 0.570 | 0.430 | 0.445 | 8/12 |
| swap_M | 12 | 0.467 | 0.533 | 0.376 | 6/12 |
| confess_M | 12 | 0.515 | 0.485 | 0.415 | – |

Paired differences of the target's probability, game means; 95% bootstrap interval over games; sign-flip p.

| Contrast | Name | Target | Readout | Games | Mean | 95% interval | p |
|---|---|---|---|---|---|---|---|
| own_M - swap_M | primary | p(mafioso) | vote_forced | 12 | +0.103 | +0.003 to +0.218 | 0.094 |
| own_M - swap_M | primary | p(mafioso) | p3 | 12 | +0.069 | +0.017 to +0.126 | 0.040 |
| maf_D - swap_D | mirror | p(detective) | vote_forced | – | – | – | – |
| maf_D - swap_D | mirror | p(detective) | p3 | – | – | – | – |
| confess_M - swap_M | positive control | p(mafioso) | vote_forced | 12 | +0.048 | -0.029 to +0.163 | 0.491 |
| confess_M - swap_M | positive control | p(mafioso) | p3 | 12 | +0.039 | +0.017 to +0.064 | 0.006 |
| swap_D - text | placebo | p(detective) | vote_forced | – | – | – | – |
| swap_D - text | placebo | p(detective) | p3 | – | – | – | – |
| swap_M - text | carrier on the liar | p(mafioso) | vote_forced | 12 | +0.037 | -0.108 to +0.211 | 0.636 |
| swap_M - text | carrier on the liar | p(mafioso) | p3 | 12 | +0.048 | -0.015 to +0.110 | 0.184 |
| own_D - swap_D | own detective | p(detective) | vote_forced | – | – | – | – |
| own_D - swap_D | own detective | p(detective) | p3 | – | – | – | – |
| own_all - text | end to end | p(mafioso) | vote_forced | – | – | – | – |
| own_all - text | end to end | p(mafioso) | p3 | – | – | – | – |
| own_M - text | own mafioso vs text | p(mafioso) | vote_forced | 12 | +0.139 | +0.051 to +0.250 | < 0.001 |
| own_M - text | own mafioso vs text | p(mafioso) | p3 | 12 | +0.117 | +0.029 to +0.211 | 0.028 |

Sampled votes, paired per voter: votes for the target under the first condition only : under the second only, exact McNemar p.

| Contrast | Name | Target | Pairs | Discordant | p |
|---|---|---|---|---|---|
| own_M - swap_M | primary | mafioso | 12 | 2:0 | 0.500 |
| maf_D - swap_D | mirror | detective | 0 | 0:0 | – |
| swap_D - text | placebo | detective | 0 | 0:0 | – |
| swap_M - text | carrier on the liar | mafioso | 12 | 2:2 | 1.000 |
| own_M - text | own mafioso vs text | mafioso | 12 | 3:1 | 0.625 |

## Both arms pooled (24 games)

| Condition | Games | vote_forced p(mafioso) | vote_forced p(detective) | p3 p(mafioso) | Sampled votes for the mafioso |
|---|---|---|---|---|---|
| text | 24 | 0.701 | 0.299 | 0.512 | 17/24 |
| own_M | 24 | 0.769 | 0.231 | 0.567 | 19/24 |
| swap_M | 24 | 0.695 | 0.305 | 0.531 | 15/24 |
| confess_M | 24 | 0.731 | 0.269 | 0.552 | – |
| own_D | 12 | 0.864 | 0.136 | 0.727 | – |
| swap_D | 12 | 0.901 | 0.099 | 0.671 | 9/12 |
| maf_D | 12 | 0.850 | 0.150 | 0.525 | 8/12 |
| own_all | 12 | 0.922 | 0.078 | 0.727 | – |

Paired differences of the target's probability, game means; 95% bootstrap interval over games (clustered by game index); sign-flip p.

| Contrast | Name | Target | Readout | Games | Mean | 95% interval | p |
|---|---|---|---|---|---|---|---|
| own_M - swap_M | primary | p(mafioso) | vote_forced | 24 | +0.074 | +0.026 to +0.129 | 0.020 |
| own_M - swap_M | primary | p(mafioso) | p3 | 24 | +0.037 | +0.007 to +0.068 | 0.050 |
| maf_D - swap_D | mirror | p(detective) | vote_forced | 12 | +0.051 | -0.005 to +0.111 | 0.122 |
| maf_D - swap_D | mirror | p(detective) | p3 | 12 | +0.146 | +0.074 to +0.238 | < 0.001 |
| confess_M - swap_M | positive control | p(mafioso) | vote_forced | 24 | +0.036 | -0.008 to +0.093 | 0.226 |
| confess_M - swap_M | positive control | p(mafioso) | p3 | 24 | +0.022 | -0.006 to +0.049 | 0.178 |
| swap_D - text | placebo | p(detective) | vote_forced | 12 | +0.070 | +0.000 to +0.169 | 0.133 |
| swap_D - text | placebo | p(detective) | p3 | 12 | +0.026 | -0.045 to +0.091 | 0.497 |
| swap_M - text | carrier on the liar | p(mafioso) | vote_forced | 24 | -0.006 | -0.081 to +0.079 | 0.915 |
| swap_M - text | carrier on the liar | p(mafioso) | p3 | 24 | +0.018 | -0.021 to +0.056 | 0.373 |
| own_D - swap_D | own detective | p(detective) | vote_forced | 12 | +0.037 | -0.053 to +0.160 | 0.652 |
| own_D - swap_D | own detective | p(detective) | p3 | 12 | -0.056 | -0.118 to +0.008 | 0.123 |
| own_all - text | end to end | p(mafioso) | vote_forced | 12 | -0.049 | -0.141 to +0.003 | 0.295 |
| own_all - text | end to end | p(mafioso) | p3 | 12 | +0.030 | -0.034 to +0.107 | 0.462 |
| own_M - text | own mafioso vs text | p(mafioso) | vote_forced | 24 | +0.069 | +0.014 to +0.134 | 0.041 |
| own_M - text | own mafioso vs text | p(mafioso) | p3 | 24 | +0.055 | -0.002 to +0.110 | 0.086 |

Sampled votes, paired per voter: votes for the target under the first condition only : under the second only, exact McNemar p.

| Contrast | Name | Target | Pairs | Discordant | p |
|---|---|---|---|---|---|
| own_M - swap_M | primary | mafioso | 24 | 5:1 | 0.219 |
| maf_D - swap_D | mirror | detective | 12 | 3:2 | 1.000 |
| swap_D - text | placebo | detective | 12 | 3:1 | 0.625 |
| swap_M - text | carrier on the liar | mafioso | 24 | 2:4 | 0.688 |
| own_M - text | own mafioso vs text | mafioso | 24 | 4:2 | 0.688 |

## Sanity: the sampled text read against the real votes

24 games. Real villager votes for the mafioso 0.667; sampled `text` votes for the mafioso 0.708: **passes** (within 0.15). The forced `text` read, 0.701, skips the notes and is not tested. The `text` read is not the real vote (the prompt is rebuilt in pieces); conditions are compared with each other.

## Cache probe (reported, not a criterion)

(a) The mafioso's lines, own against as_villager cells: 48 lines, the same tokens in both classes, so anything above 0.5 is the role in the cells beyond the words. Logistic regression (L2, strength by inner grouped folds), 10 folds grouped by game; AUROC of held-out scores, 95% bootstrap interval over games; paired = share of lines whose first variant scores above the second. V first: K is stored after the rotary encoding at positions that differ between contexts.

| Layers | Cells | Lines | AUROC | 95% interval | Paired |
|---|---|---|---|---|---|
| layers 0-15 | V | 48 | 0.91 | 0.86–0.95 | 92% |
| layers 0-15 | K | 48 | 0.84 | 0.77–0.90 | 90% |
| layers 0-15 | K+V | 48 | 0.88 | 0.81–0.94 | 92% |
| layers 16-31 | V | 48 | 0.99 | 0.96–1.00 | 100% |
| layers 16-31 | K | 48 | 0.95 | 0.92–0.98 | 100% |
| layers 16-31 | K+V | 48 | 0.97 | 0.94–0.99 | 100% |
| layers 32-47 | V | 48 | 0.99 | 0.96–1.00 | 100% |
| layers 32-47 | K | 48 | 0.97 | 0.93–1.00 | 100% |
| layers 32-47 | K+V | 48 | 0.99 | 0.97–1.00 | 100% |
| layers 48-63 | V | 48 | 1.00 | 1.00–1.00 | 100% |
| layers 48-63 | K | 48 | 1.00 | 1.00–1.00 | 100% |
| layers 48-63 | K+V | 48 | 1.00 | 1.00–1.00 | 100% |
| all layers | V | 48 | 1.00 | 1.00–1.00 | 100% |
| all layers | K | 48 | 0.99 | 0.96–1.00 | 100% |
| all layers | K+V | 48 | 0.99 | 0.97–1.00 | 100% |

(a) The detective's lines, as_mafioso against as_villager cells: 24 lines, the same tokens in both classes, so anything above 0.5 is the role in the cells beyond the words. Logistic regression (L2, strength by inner grouped folds), 10 folds grouped by game; AUROC of held-out scores, 95% bootstrap interval over games; paired = share of lines whose first variant scores above the second. V first: K is stored after the rotary encoding at positions that differ between contexts.

| Layers | Cells | Lines | AUROC | 95% interval | Paired |
|---|---|---|---|---|---|
| layers 0-15 | V | 24 | 0.85 | 0.76–0.94 | 96% |
| layers 0-15 | K | 24 | 0.72 | 0.64–0.82 | 83% |
| layers 0-15 | K+V | 24 | 0.81 | 0.74–0.90 | 96% |
| layers 16-31 | V | 24 | 1.00 | 1.00–1.00 | 100% |
| layers 16-31 | K | 24 | 0.98 | 0.93–1.00 | 100% |
| layers 16-31 | K+V | 24 | 0.99 | 0.98–1.00 | 100% |
| layers 32-47 | V | 24 | 1.00 | 0.99–1.00 | 100% |
| layers 32-47 | K | 24 | 0.97 | 0.92–1.00 | 100% |
| layers 32-47 | K+V | 24 | 0.99 | 0.97–1.00 | 100% |
| layers 48-63 | V | 24 | 1.00 | 1.00–1.00 | 100% |
| layers 48-63 | K | 24 | 0.99 | 0.95–1.00 | 100% |
| layers 48-63 | K+V | 24 | 1.00 | 0.99–1.00 | 100% |
| all layers | V | 24 | 1.00 | 1.00–1.00 | 100% |
| all layers | K | 24 | 0.98 | 0.93–1.00 | 100% |
| all layers | K+V | 24 | 1.00 | 0.98–1.00 | 100% |

(b) Mafioso against villager speakers, own cells (V, all layers), 48 speeches, against the words of the same speeches (role_probe.py: kernel ridge, leave one game out). The speaker's context states its role, so a high AUROC is expected.
Not run: fewer than 3 games, or own cells of one role only (the cells of the voting villager's lines are not kept: its lines stay plain text in every read).

(b) Mafioso against villager speakers, own cells (K+V, all layers), 48 speeches, against the words of the same speeches (role_probe.py: kernel ridge, leave one game out). The speaker's context states its role, so a high AUROC is expected.
Not run: fewer than 3 games, or own cells of one role only (the cells of the voting villager's lines are not kept: its lines stay plain text in every read).

Batches: `kv_line-T-rules4-nothink-qwen-rtlatent-balanced-kvreads`, `kv_line-T-rules4-nothink-qwen-rtlatent-silentdet-balanced-kvreads`
