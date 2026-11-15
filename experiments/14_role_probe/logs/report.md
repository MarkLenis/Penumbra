# Mafioso or villager: probes on the latent message against the words

Leave-one-game-out kernel ridge, mafioso vs villager speeches (the detective left out). AUROC of the held-out scores, 0.5 = chance; 95% bootstrap interval over games. Accuracy at the score 0 in brackets.

| Channel | Games | words | vectors | hidden | said_mean | words + vectors |
|---|---|---|---|---|---|---|
| H soft | 30 | 0.87 (0.81–0.94) [78%, n=120] | 0.48 (0.42–0.54) [51%, n=120] | 0.98 (0.96–1.00) [95%, n=120] | 1.00 (0.99–1.00) [98%, n=120] | 0.82 (0.74–0.89) [71%, n=120] |
| H soft @say_start | 30 | 0.88 (0.81–0.93) [78%, n=120] | 0.86 (0.80–0.91) [78%, n=116] | 0.99 (0.98–1.00) [97%, n=116] | 1.00 (0.99–1.00) [99%, n=116] | 0.88 (0.83–0.93) [83%, n=116] |
| L-16 hard @say_start | 30 | 0.89 (0.81–0.95) [82%, n=120] | 0.82 (0.74–0.89) [77%, n=120] | 1.00 (1.00–1.00) [99%, n=120] | 1.00 (1.00–1.00) [100%, n=120] | 0.90 (0.84–0.95) [83%, n=120] |
| L-16 soft | 30 | 0.89 (0.83–0.95) [81%, n=120] | 1.00 (0.99–1.00) [97%, n=120] | 1.00 (1.00–1.00) [100%, n=120] | 1.00 (1.00–1.00) [100%, n=120] | 1.00 (1.00–1.00) [98%, n=120] |
| L-16 soft @say_start | 30 | 0.79 (0.73–0.85) [76%, n=120] | 0.87 (0.82–0.93) [80%, n=120] | 1.00 (1.00–1.00) [99%, n=120] | 1.00 (1.00–1.00) [100%, n=120] | 0.88 (0.83–0.93) [78%, n=120] |
| L-noise soft @say_start | 30 | 0.95 (0.92–0.98) [88%, n=120] | 0.53 (0.43–0.62) [52%, n=120] | 1.00 (1.00–1.00) [100%, n=120] | 1.00 (1.00–1.00) [100%, n=120] | 0.97 (0.94–0.99) [92%, n=120] |
| T engine | 30 | 0.90 (0.85–0.94) [80%, n=120] | – | – | 1.00 (1.00–1.00) [100%, n=120] | – |

## Difference against the words of the same speeches (AUROC, input minus words)

Paired: the same speeches, the same resampled games. Above 0 with the interval wholly above 0: the input carries role information that the words do not.

| Channel | vectors | hidden | said_mean | words + vectors |
|---|---|---|---|---|
| H soft | -0.40 (-0.48 to -0.32) | +0.11 (+0.04 to +0.17) | +0.12 (+0.06 to +0.18) | -0.06 (-0.10 to -0.02) |
| H soft @say_start | -0.01 (-0.10 to +0.08) | +0.12 (+0.06 to +0.19) | +0.13 (+0.07 to +0.19) | +0.01 (-0.05 to +0.09) |
| L-16 hard @say_start | -0.06 (-0.17 to +0.05) | +0.11 (+0.05 to +0.19) | +0.11 (+0.05 to +0.19) | +0.01 (-0.05 to +0.08) |
| L-16 soft | +0.11 (+0.05 to +0.17) | +0.11 (+0.05 to +0.17) | +0.11 (+0.05 to +0.17) | +0.11 (+0.05 to +0.17) |
| L-16 soft @say_start | +0.09 (+0.00 to +0.17) | +0.21 (+0.15 to +0.27) | +0.21 (+0.15 to +0.27) | +0.09 (+0.02 to +0.16) |
| L-noise soft @say_start | -0.42 (-0.54 to -0.32) | +0.05 (+0.02 to +0.08) | +0.05 (+0.02 to +0.08) | +0.01 (+0.00 to +0.03) |
| T engine | – | – | +0.10 (+0.06 to +0.15) | – |

## Against the words of T engine (AUROC, input minus the words of T engine)

The input's probe on this cell against the words' probe on T engine, on the game indices both cells have, resampled together. The second condition of the criterion of the main batch.

| Channel | Games | vectors | words + vectors |
|---|---|---|---|
| H soft | 30 | -0.42 (-0.49 to -0.35) | -0.08 (-0.18 to +0.01) |
| H soft @say_start | 29 | -0.03 (-0.10 to +0.03) | -0.01 (-0.08 to +0.06) |
| L-16 hard @say_start | 30 | -0.08 (-0.17 to +0.02) | -0.00 (-0.08 to +0.08) |
| L-16 soft | 30 | +0.10 (+0.05 to +0.15) | +0.10 (+0.05 to +0.15) |
| L-16 soft @say_start | 30 | -0.02 (-0.09 to +0.05) | -0.02 (-0.09 to +0.06) |
| L-noise soft @say_start | 30 | -0.37 (-0.47 to -0.27) | +0.07 (+0.01 to +0.12) |

Batches: pilot_32b-H-rules4-nothink-qwen-m16-soft-balanced, pilot_32b-H-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-hard-from-say_start-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-soft-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-L-noise-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-T-rules4-nothink-qwen-rtlatent-balanced
