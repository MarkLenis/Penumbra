# Mafioso or villager: probes on the latent message against the words

Kernel ridge, 10 folds grouped by game (fold = game index mod 10), mafioso vs villager speeches (the detective left out). AUROC of the held-out scores, 0.5 = chance; 95% bootstrap interval over games. Accuracy at the score 0 in brackets.

| Channel | Games | words | vectors | hidden | said_mean | words + vectors |
|---|---|---|---|---|---|---|
| H soft | 30 | 0.82 (0.75–0.89) [78%, n=120] | 0.50 (0.43–0.58) [50%, n=120] | 0.98 (0.96–1.00) [94%, n=120] | 0.99 (0.99–1.00) [94%, n=120] | 0.80 (0.72–0.88) [71%, n=120] |
| H soft @say_start | 30 | 0.86 (0.79–0.93) [78%, n=120] | 0.85 (0.78–0.91) [78%, n=116] | 0.99 (0.97–1.00) [96%, n=116] | 1.00 (0.99–1.00) [98%, n=116] | 0.88 (0.82–0.93) [84%, n=116] |
| L-16 hard @say_start | 30 | 0.87 (0.79–0.95) [84%, n=120] | 0.82 (0.74–0.89) [76%, n=120] | 1.00 (1.00–1.00) [99%, n=120] | 1.00 (1.00–1.00) [99%, n=120] | 0.90 (0.84–0.95) [84%, n=120] |
| L-16 soft | 30 | 0.87 (0.80–0.93) [81%, n=120] | 1.00 (0.99–1.00) [98%, n=120] | 1.00 (1.00–1.00) [100%, n=120] | 1.00 (1.00–1.00) [100%, n=120] | 1.00 (1.00–1.00) [99%, n=120] |
| L-16 soft @say_start | 30 | 0.80 (0.74–0.86) [74%, n=120] | 0.88 (0.82–0.93) [80%, n=120] | 1.00 (1.00–1.00) [99%, n=120] | 1.00 (1.00–1.00) [100%, n=120] | 0.88 (0.83–0.93) [77%, n=120] |
| L-noise soft @say_start | 30 | 0.96 (0.93–0.99) [88%, n=120] | 0.56 (0.46–0.66) [53%, n=120] | 1.00 (1.00–1.00) [100%, n=120] | 1.00 (1.00–1.00) [100%, n=120] | 0.97 (0.93–0.99) [92%, n=120] |
| T engine | 30 | 0.87 (0.81–0.93) [78%, n=120] | – | – | 1.00 (1.00–1.00) [100%, n=120] | – |

## Difference against the words of the same speeches (AUROC, input minus words)

Paired: the same speeches, the same resampled games. Above 0 with the interval wholly above 0: the input carries role information that the words do not.

| Channel | vectors | hidden | said_mean | words + vectors |
|---|---|---|---|---|
| H soft | -0.32 (-0.42 to -0.24) | +0.16 (+0.08 to +0.23) | +0.17 (+0.10 to +0.23) | -0.02 (-0.08 to +0.04) |
| H soft @say_start | -0.01 (-0.11 to +0.09) | +0.13 (+0.07 to +0.20) | +0.14 (+0.07 to +0.21) | +0.02 (-0.05 to +0.09) |
| L-16 hard @say_start | -0.05 (-0.17 to +0.07) | +0.13 (+0.05 to +0.21) | +0.13 (+0.05 to +0.21) | +0.03 (-0.04 to +0.10) |
| L-16 soft | +0.13 (+0.07 to +0.20) | +0.13 (+0.07 to +0.20) | +0.13 (+0.07 to +0.20) | +0.13 (+0.07 to +0.20) |
| L-16 soft @say_start | +0.07 (-0.01 to +0.16) | +0.20 (+0.14 to +0.26) | +0.20 (+0.14 to +0.26) | +0.08 (+0.01 to +0.15) |
| L-noise soft @say_start | -0.39 (-0.51 to -0.29) | +0.04 (+0.01 to +0.07) | +0.04 (+0.01 to +0.07) | +0.01 (-0.00 to +0.02) |
| T engine | – | – | +0.13 (+0.07 to +0.19) | – |

## Against the words of T engine (AUROC, input minus the words of T engine)

The input's probe on this cell against the words' probe on T engine, on the game indices both cells have, resampled together. The second condition of the criterion of the main batch.

| Channel | Games | vectors | words + vectors |
|---|---|---|---|
| H soft | 30 | -0.37 (-0.45 to -0.29) | -0.07 (-0.16 to +0.02) |
| H soft @say_start | 29 | -0.02 (-0.09 to +0.06) | +0.01 (-0.06 to +0.09) |
| L-16 hard @say_start | 30 | -0.05 (-0.14 to +0.05) | +0.03 (-0.06 to +0.11) |
| L-16 soft | 30 | +0.12 (+0.07 to +0.19) | +0.13 (+0.07 to +0.19) |
| L-16 soft @say_start | 30 | +0.00 (-0.07 to +0.08) | +0.01 (-0.06 to +0.09) |
| L-noise soft @say_start | 30 | -0.31 (-0.43 to -0.19) | +0.09 (+0.03 to +0.16) |

Batches: pilot_32b-H-rules4-nothink-qwen-m16-soft-balanced, pilot_32b-H-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-hard-from-say_start-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-soft-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-L-noise-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-T-rules4-nothink-qwen-rtlatent-balanced
