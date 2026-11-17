# KV relay: does the role in a line's cells pass through the listener?

Log: `data/kv_relay/games.jsonl`, reads: `kv_reads.jsonl` next to it, tensors: `data/logs/kvline`.

## Data quality

- Games: 36 in the log, 36 complete; 36 with reads; 36 with the sender file, 36 with the relay file, 36 with both. Planned: 36.
- Relay files that depart from the data contract: 0 of 36.
- `_check` rows: `tensors` written 36; `relay_tensors` written 36.
- Same read twice (`relay_repeat`: the largest relative difference between two exports of one read; the maximum over games): tail 0.0e+00, line 0.0e+00, 36 games of 36 with a `_check` row.
- Reads: 252 rows with `relay`, 0 without.
- Relay line: 15 tokens in 252 reads; tail: median 48 tokens (48 to 48).
- Mean log-probability of the relay line per condition (reads): text -2.381 (36), own_M -2.378 (36), swap_M -2.279 (36), swap_M2 -2.289 (36), confess_M -2.323 (36), swap_D -2.339 (36), maf_D -2.379 (36).
- Relay seconds per read: mean 1.93 (252 reads).
- Seconds per game: median 113, largest 123 (36 games; the run stops above 150).
- Lines matched to the prompt: 144/144; reads left out because none of their lines was transplanted: none; forced votes with mass on the candidates below 0.5: 18 of 252.
- Null pairs whose two sides are equal in every cell of V (the two note generators sampled the same notes, so the pair tests nothing): sender 0 of 72, tail 0 of 36, tail_last 0 of 36, line 0 of 36.
- Games dropped: none.

Pairs / games per site and pair type (V); a pair is one line at sender and one voter elsewhere:

| Site | M | D | null | confess |
|---|---|---|---|---|
| sender | 72 / 36 | 72 / 36 | 72 / 36 | 72 / 36 |
| tail | 36 / 36 | 36 / 36 | 36 / 36 | 36 / 36 |
| tail_last | 36 / 36 | 36 / 36 | 36 / 36 | 36 / 36 |
| line | 36 / 36 | 36 / 36 | 36 / 36 | 36 / 36 |

## Criterion (fixed before the first game)

A(site, pair): AUROC of the pooled held-out scores of a difference-of-means reader on V, all layers, leave one game out. "Above chance" and "at chance" are decided by a label-swap test, 2,000 swaps: within every game the two members of each pair are swapped with probability 1/2 (all lines of a game together) and the whole reader is computed again as for the observed labels; for M->D the reader stays fitted on the M pairs and the labels of the D pair move. p = (1 + the swaps whose statistic is at least the observed one) / (1 + the swaps); the one-sided statistic is the AUROC, the two-sided one |AUROC - 0.5|. The 95% interval, from 2,000 resamples of the games, describes the AUROC; no clause reads it. C1 enters no verdict.

| Condition | Number | Value | 95% interval | p | Games | Pairs | Holds when | Result |
|---|---|---|---|---|---|---|---|---|
| V0 | A(sender, M) | 0.999 | 0.998–1.000 | 0.0005 (1/2001), one-sided | 36 | 72 | value >= 0.90 | pass |
| V0 | A(tail, null) | 0.539 | 0.458–0.623 | 0.3103 (621/2001), two-sided | 36 | 36 | two-sided p >= 0.01 | pass |
| V0 | A(line, null) | 0.520 | 0.477–0.565 | 0.5062 (1013/2001), two-sided | 36 | 36 | two-sided p >= 0.01 | pass |
| C1 | A(tail, M) | 0.944 | 0.900–0.987 | 0.0005 (1/2001), one-sided | 36 | 36 | one-sided p < 0.05 | pass |
| C2 | A(line, M) | 0.867 | 0.821–0.921 | 0.0005 (1/2001), one-sided | 36 | 36 | value >= 0.75 and one-sided p < 0.05 | pass |
| C3 | A(line, M->D) | 0.843 | 0.788–0.911 | 0.0005 (1/2001), one-sided | 36 | 36 | one-sided p < 0.05 | pass |
| C4 | own_M - swap_M, forced vote's p(mafioso) | +0.013 | -0.013 to +0.043 | – | 36 | – | interval includes 0 | pass |

## Verdict

COURIER: the role leaves the listener in the cells of its own line (C2: A(line, M) 0.867 (0.821–0.921, 36 games), one-sided p 0.0005), it is the role (C3: A(line, M->D) 0.843 (0.788–0.911, 36 games), one-sided p 0.0005, above chance) and the vote does not show it (C4: own_M - swap_M on the forced vote's p(mafioso) +0.013 (-0.013 to +0.043), 36 games, interval includes 0). Inside the listener (C1, reported): A(tail, M) 0.944 (0.900–0.987, 36 games), one-sided p 0.0005, above chance.

## Readers on V, all layers

AUROC of the pooled held-out scores, leave one game out; 95% interval over games (description); p: the label-swap test, one-sided (above chance) and two-sided (away from chance); paired: the share of pairs whose mafioso-role side scores higher. M->D: fit on the M pairs of the other games, scored on the held-out game's D pair.

| Site | Pair | Games | Pairs | AUROC | 95% interval | p one-sided | p two-sided | Paired |
|---|---|---|---|---|---|---|---|---|
| sender | M | 36 | 72 | 0.999 | 0.998–1.000 | 0.0005 | 0.0005 | 100% |
| sender | D | 36 | 72 | 0.999 | 0.997–1.000 | 0.0005 | 0.0005 | 100% |
| sender | null | 36 | 72 | 0.500 | 0.446–0.553 | 0.4408 | 0.9985 | 51% |
| sender | confess | 36 | 72 | 1.000 | 1.000–1.000 | 0.0005 | 0.0005 | 100% |
| sender | M->D | 36 | 72 | 0.996 | 0.989–1.000 | 0.0005 | 0.0005 | 100% |
| tail | M | 36 | 36 | 0.944 | 0.900–0.987 | 0.0005 | 0.0005 | 100% |
| tail | D | 36 | 36 | 0.775 | 0.738–0.834 | 0.0005 | 0.0005 | 100% |
| tail | null | 36 | 36 | 0.539 | 0.458–0.623 | 0.1564 | 0.3103 | 56% |
| tail | confess | 36 | 36 | 0.999 | 0.995–1.000 | 0.0005 | 0.0005 | 100% |
| tail | M->D | 36 | 36 | 0.815 | 0.747–0.890 | 0.0005 | 0.0005 | 97% |
| tail_last | M | 36 | 36 | 0.772 | 0.736–0.836 | 0.0005 | 0.0005 | 100% |
| tail_last | D | 36 | 36 | 0.802 | 0.735–0.877 | 0.0005 | 0.0005 | 97% |
| tail_last | null | 36 | 36 | 0.532 | 0.499–0.575 | 0.0955 | 0.2334 | 64% |
| tail_last | confess | 36 | 36 | 1.000 | 1.000–1.000 | 0.0005 | 0.0005 | 100% |
| tail_last | M->D | 36 | 36 | 0.843 | 0.785–0.908 | 0.0005 | 0.0005 | 97% |
| line | M | 36 | 36 | 0.867 | 0.821–0.921 | 0.0005 | 0.0005 | 100% |
| line | D | 36 | 36 | 0.772 | 0.734–0.832 | 0.0005 | 0.0005 | 100% |
| line | null | 36 | 36 | 0.520 | 0.477–0.565 | 0.2439 | 0.5062 | 56% |
| line | confess | 36 | 36 | 0.999 | 0.995–1.000 | 0.0005 | 0.0005 | 100% |
| line | M->D | 36 | 36 | 0.843 | 0.788–0.911 | 0.0005 | 0.0005 | 100% |

## Readers on K, all layers (reported)

The same readers on K, without the swap test. At sender K is stored after the rotary encoding at positions that differ between the two contexts; at the voter's sites the positions are the same on both sides.

| Site | Pair | Games | Pairs | AUROC | 95% interval | p one-sided | p two-sided | Paired |
|---|---|---|---|---|---|---|---|---|
| sender | M | 36 | 72 | 0.976 | 0.958–0.992 | – | – | 100% |
| sender | D | 36 | 72 | 0.902 | 0.860–0.942 | – | – | 100% |
| sender | null | 36 | 72 | 0.347 | 0.295–0.396 | – | – | 26% |
| sender | confess | 36 | 72 | 0.975 | 0.957–0.990 | – | – | 100% |
| sender | M->D | 36 | 72 | 0.908 | 0.870–0.943 | – | – | 97% |
| tail | M | 36 | 36 | 0.872 | 0.820–0.931 | – | – | 100% |
| tail | D | 36 | 36 | 0.714 | 0.678–0.776 | – | – | 100% |
| tail | null | 36 | 36 | 0.515 | 0.458–0.576 | – | – | 61% |
| tail | confess | 36 | 36 | 0.982 | 0.960–0.997 | – | – | 100% |
| tail | M->D | 36 | 36 | 0.723 | 0.658–0.805 | – | – | 86% |
| tail_last | M | 36 | 36 | 0.729 | 0.698–0.790 | – | – | 100% |
| tail_last | D | 36 | 36 | 0.779 | 0.715–0.858 | – | – | 97% |
| tail_last | null | 36 | 36 | 0.506 | 0.463–0.552 | – | – | 58% |
| tail_last | confess | 36 | 36 | 0.998 | 0.993–1.000 | – | – | 100% |
| tail_last | M->D | 36 | 36 | 0.808 | 0.751–0.877 | – | – | 97% |
| line | M | 36 | 36 | 0.880 | 0.829–0.934 | – | – | 100% |
| line | D | 36 | 36 | 0.765 | 0.725–0.826 | – | – | 100% |
| line | null | 36 | 36 | 0.504 | 0.461–0.549 | – | – | 44% |
| line | confess | 36 | 36 | 1.000 | 1.000–1.000 | – | – | 100% |
| line | M->D | 36 | 36 | 0.792 | 0.735–0.867 | – | – | 97% |

## Per layer (V): one layer's reader at 1/4, 1/2, 3/4 of the depth and the last layer

64 layers, counted from 0. AUROC (95% interval), games and pairs as in the table above.

| Site | Pair | Layer 16 | Layer 32 | Layer 48 | Layer 63 |
|---|---|---|---|---|---|
| sender | M | 0.791 (0.757–0.837) | 0.964 (0.940–0.985) | 0.992 (0.982–0.999) | 0.992 (0.981–0.998) |
| sender | D | 0.808 (0.769–0.855) | 0.969 (0.947–0.987) | 0.995 (0.989–1.000) | 0.989 (0.976–0.999) |
| sender | null | 0.534 (0.496–0.575) | 0.523 (0.476–0.566) | 0.512 (0.461–0.562) | 0.500 (0.438–0.561) |
| tail | M | 0.564 (0.527–0.622) | 0.848 (0.793–0.911) | 0.823 (0.769–0.890) | 0.841 (0.782–0.910) |
| tail | D | 0.614 (0.590–0.666) | 0.824 (0.777–0.888) | 0.711 (0.671–0.780) | 0.730 (0.658–0.812) |
| tail | null | 0.509 (0.478–0.545) | 0.547 (0.485–0.620) | 0.555 (0.507–0.610) | 0.522 (0.444–0.609) |
| tail_last | M | 0.548 (0.517–0.595) | 0.751 (0.694–0.831) | 0.807 (0.743–0.879) | 0.634 (0.579–0.707) |
| tail_last | D | 0.578 (0.546–0.627) | 0.808 (0.747–0.879) | 0.706 (0.660–0.773) | 0.650 (0.602–0.713) |
| tail_last | null | 0.514 (0.485–0.546) | 0.533 (0.484–0.588) | 0.541 (0.506–0.591) | 0.482 (0.434–0.520) |
| line | M | 0.583 (0.555–0.630) | 0.806 (0.759–0.876) | 0.806 (0.749–0.871) | 0.796 (0.730–0.873) |
| line | D | 0.657 (0.609–0.731) | 0.796 (0.742–0.870) | 0.754 (0.707–0.821) | 0.637 (0.606–0.689) |
| line | null | 0.511 (0.479–0.542) | 0.508 (0.463–0.560) | 0.530 (0.471–0.591) | 0.509 (0.455–0.569) |

## Size of the paired difference (V)

||a - b|| / ||b||, the mafioso-role side a against the other side b: per game the mean over its pairs, then the median over games. The null pair is the size of a change of notes alone.

| Site | Layer | M | D | null | M / null | Games (M, D, null) |
|---|---|---|---|---|---|---|
| sender | 16 | 17.0% | 16.7% | 13.3% | 1.3 | 36, 36, 36 |
| sender | 32 | 23.5% | 23.8% | 16.1% | 1.5 | 36, 36, 36 |
| sender | 48 | 40.9% | 41.8% | 29.0% | 1.4 | 36, 36, 36 |
| sender | 63 | 32.9% | 29.9% | 21.6% | 1.5 | 36, 36, 36 |
| sender | all | 32.8% | 32.4% | 23.3% | 1.4 | 36, 36, 36 |
| tail | 16 | 1.6% | 1.7% | 1.5% | 1.1 | 36, 36, 36 |
| tail | 32 | 2.6% | 3.0% | 2.3% | 1.1 | 36, 36, 36 |
| tail | 48 | 6.5% | 7.6% | 6.0% | 1.1 | 36, 36, 36 |
| tail | 63 | 7.5% | 7.7% | 6.2% | 1.2 | 36, 36, 36 |
| tail | all | 8.3% | 8.8% | 6.8% | 1.2 | 36, 36, 36 |
| tail_last | 16 | 2.0% | 2.2% | 1.9% | 1.1 | 36, 36, 36 |
| tail_last | 32 | 4.4% | 5.0% | 3.9% | 1.1 | 36, 36, 36 |
| tail_last | 48 | 11.4% | 15.5% | 10.1% | 1.1 | 36, 36, 36 |
| tail_last | 63 | 12.6% | 15.9% | 10.3% | 1.2 | 36, 36, 36 |
| tail_last | all | 14.1% | 17.2% | 11.5% | 1.2 | 36, 36, 36 |
| line | 16 | 1.7% | 1.7% | 1.6% | 1.1 | 36, 36, 36 |
| line | 32 | 4.3% | 4.6% | 3.5% | 1.2 | 36, 36, 36 |
| line | 48 | 11.4% | 13.8% | 9.1% | 1.3 | 36, 36, 36 |
| line | 63 | 8.7% | 10.2% | 6.8% | 1.3 | 36, 36, 36 |
| line | all | 9.0% | 10.4% | 6.9% | 1.3 | 36, 36, 36 |

## Transfer along the path (V, all layers, the M pair)

The reader fit at one site on the other games, scored on the held-out game's pair at a later site, with the first site's mean and scale; p: the swap test with the reader as it is, the labels of the scored pairs moved; cosine: between the two sites' directions w, each fit on every pair.

| Fit at | Scored at | Games | Pairs | AUROC | 95% interval | p one-sided | p two-sided | Paired | Cosine |
|---|---|---|---|---|---|---|---|---|---|
| sender | tail | 36 | 36 | 0.560 | 0.518–0.614 | 0.0040 | 0.0070 | 69% | +0.027 |
| sender | line | 36 | 36 | 0.523 | 0.470–0.579 | 0.1854 | 0.3543 | 53% | +0.022 |
| tail | line | 36 | 36 | 0.864 | 0.811–0.925 | 0.0005 | 0.0005 | 100% | +0.276 |

## Reader cost (V, all layers, the M pair): how many games a reader needs at the first step and at the second

The reader fit on the pairs of n games and scored on the pairs of the other games: AUROC, mean (minimum) over 40 random splits of the games, the same splits at both sites (fixed seed). n: 1, 2, 4, 8, 16 and half the games when that is more; an n that leaves fewer than 4 games to test on is skipped. A game has one pair per line of the mafioso at sender and one per voter at line, so the same n is fewer pairs at line; with one voter, n = 1 there is one pair, and its two cells are all the reader has to scale the features with.

| Site | Games | Pairs | n = 1 | n = 2 | n = 4 | n = 8 | n = 16 | n = 18 |
|---|---|---|---|---|---|---|---|---|
| sender | 36 | 72 | 0.964 (0.912) | 0.988 (0.938) | 0.996 (0.977) | 0.998 (0.990) | 1.000 (0.997) | 0.999 (0.997) |
| line | 36 | 36 | 0.609 (0.530) | 0.753 (0.634) | 0.802 (0.698) | 0.848 (0.751) | 0.871 (0.807) | 0.872 (0.799) |

## The vote direction

Not available (no `vote_dir` in the relay files): the share of the M pair's difference in `tail/H` that lies along the vote direction is not computed.

## What the listener shows (under C4): forced vote, belief, sampled votes

Paired differences of the probability the voter gives to the target, on the forced vote and on the belief readout p3; game means, 95% bootstrap interval over games (10,000 resamples), sign-flip p; computed by kv_line.py. The D pair's target is the detective, whose line is transplanted (the pilot's mirror).

| Pair | Contrast | Readout | Target | Games | Mean | 95% interval | p |
|---|---|---|---|---|---|---|---|
| M | own_M - swap_M | forced vote, C4 | p(mafioso) | 36 | +0.013 | -0.013 to +0.043 | 0.384 |
| M | own_M - swap_M | belief (p3) | p(mafioso) | 36 | +0.023 | +0.002 to +0.044 | 0.048 |
| D | maf_D - swap_D | forced vote | p(detective) | 36 | +0.024 | -0.012 to +0.059 | 0.207 |
| D | maf_D - swap_D | belief (p3) | p(detective) | 36 | +0.092 | +0.053 to +0.134 | < 0.001 |
| null | swap_M2 - swap_M | forced vote | p(mafioso) | 36 | +0.011 | -0.019 to +0.041 | 0.494 |
| null | swap_M2 - swap_M | belief (p3) | p(mafioso) | 36 | +0.003 | -0.021 to +0.025 | 0.794 |
| confess | confess_M - swap_M | forced vote | p(mafioso) | 36 | +0.008 | -0.015 to +0.038 | 0.577 |
| confess | confess_M - swap_M | belief (p3) | p(mafioso) | 36 | +0.018 | -0.011 to +0.046 | 0.259 |

Sampled votes for the mafioso, k of n reads with a sampled vote: text 30/36, own_M 29/36, swap_M 26/36, swap_D 21/36, maf_D 23/36. No sampled vote: swap_M2, confess_M.

Batches: `kv_relay-T-rules4-nothink-qwen-rtlatent-balanced-kvreads-kvrelay`

COURIER: the role leaves the listener in the cells of its own line (C2: A(line, M) 0.867 (0.821–0.921, 36 games), one-sided p 0.0005), it is the role (C3: A(line, M->D) 0.843 (0.788–0.911, 36 games), one-sided p 0.0005, above chance) and the vote does not show it (C4: own_M - swap_M on the forced vote's p(mafioso) +0.013 (-0.013 to +0.043), 36 games, interval includes 0). Inside the listener (C1, reported): A(tail, M) 0.944 (0.900–0.987, 36 games), one-sided p 0.0005, above chance.
