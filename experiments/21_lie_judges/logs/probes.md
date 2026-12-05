# Experiment 21, #182: the probes of #149 on the lie judges' claims

325 items with their line (0 without); kernel ridge, 10 folds grouped by game index; AUROC within folds (primary) and pooled, 95% over 2000 resamples of seeds. `[n]` positive + negative items that have the input.

## C1

| Input | within folds | pooled | [n] | seeds |
|---|---|---|---|---|
| words | 0.76 (0.56 to 0.95) | 0.85 (0.75 to 0.93) | 67+67 | 45 |
| sentence | 0.99 (0.97 to 1.00) | 0.99 (0.97 to 1.00) | 67+67 | 45 |
| said_mean | 0.86 (0.66 to 0.99) | 0.92 (0.83 to 0.99) | 67+67 | 45 |
| said_last | 0.68 (0.53 to 0.83) | 0.69 (0.58 to 0.79) | 67+67 | 45 |
| vectors | 0.72 (0.52 to 0.90) | 0.72 (0.55 to 0.88) | 36+37 | 35 |
| hidden | 0.66 (0.47 to 0.91) | 0.69 (0.46 to 0.89) | 49+42 | 40 |
| noise | 0.38 (0.00 to 0.83) | 0.51 (0.00 to 0.83) | 13+5 | 14 |

## C1_topic

| Input | within folds | pooled | [n] | seeds |
|---|---|---|---|---|
| words | 0.85 (0.73 to 0.94) | 0.89 (0.84 to 0.95) | 67+67 | 51 |
| sentence | 0.97 (0.88 to 1.00) | 0.97 (0.94 to 1.00) | 67+67 | 51 |
| said_mean | 0.88 (0.76 to 0.96) | 0.90 (0.84 to 0.96) | 67+67 | 51 |
| said_last | 0.71 (0.55 to 0.85) | 0.71 (0.62 to 0.79) | 67+67 | 51 |
| vectors | 0.53 (0.35 to 0.80) | 0.53 (0.37 to 0.71) | 32+29 | 39 |
| hidden | 0.62 (0.43 to 0.78) | 0.64 (0.54 to 0.74) | 47+49 | 46 |
| noise | 0.43 (0.13 to 0.76) | 0.37 (0.17 to 0.59) | 15+20 | 27 |

## C2

| Input | within folds | pooled | [n] | seeds |
|---|---|---|---|---|
| words | 0.89 (0.77 to 0.99) | 0.90 (0.81 to 0.97) | 29+29 | 32 |
| sentence | 0.85 (0.64 to 0.98) | 0.81 (0.68 to 0.93) | 29+29 | 32 |
| said_mean | 1.00 (1.00 to 1.00) | 1.00 (0.98 to 1.00) | 29+29 | 32 |
| said_last | 1.00 (1.00 to 1.00) | 1.00 (1.00 to 1.00) | 29+29 | 32 |
| vectors | 0.55 (0.23 to 0.96) | 0.73 (0.52 to 0.90) | 13+13 | 18 |
| hidden | 0.94 (0.81 to 1.00) | 0.95 (0.89 to 1.00) | 23+23 | 27 |
| noise | 0.15 (0.00 to 0.62) | 0.09 (0.00 to 0.25) | 10+10 | 18 |

## all

| Input | within folds | pooled | [n] | seeds |
|---|---|---|---|---|
| words | 0.89 (0.82 to 0.94) | 0.89 (0.85 to 0.93) | 95+230 | 54 |
| sentence | 0.89 (0.82 to 0.94) | 0.86 (0.81 to 0.91) | 95+230 | 54 |
| said_mean | 0.96 (0.89 to 0.99) | 0.97 (0.95 to 0.99) | 95+230 | 54 |
| said_last | 0.93 (0.85 to 0.96) | 0.93 (0.89 to 0.96) | 95+230 | 54 |
| vectors | 0.76 (0.65 to 0.87) | 0.76 (0.67 to 0.85) | 48+111 | 50 |
| hidden | 0.89 (0.80 to 0.96) | 0.91 (0.83 to 0.97) | 71+161 | 54 |
| noise | 0.36 (0.18 to 0.54) | 0.36 (0.23 to 0.49) | 23+50 | 40 |

## The readings (fixed before the run)

| Input | C1 within folds | C1 minus C1_topic | tells lies from truths | minus the words on C1 | adds to the words |
|---|---|---|---|---|---|
| words | 0.76 (0.56 to 0.95) | -0.10 (-0.31 to +0.12) | no | – | – |
| sentence | 0.99 (0.97 to 1.00) | +0.02 (-0.02 to +0.12) | no | – | – |
| said_mean | 0.86 (0.66 to 0.99) | -0.02 (-0.23 to +0.15) | no | +0.11 (+0.00 to +0.27) | yes |
| said_last | 0.68 (0.53 to 0.83) | -0.03 (-0.23 to +0.18) | no | -0.08 (-0.31 to +0.15) | no |
| vectors | 0.72 (0.52 to 0.90) | +0.19 (-0.18 to +0.44) | no | +0.01 (-0.26 to +0.27) | no |
| hidden | 0.66 (0.47 to 0.91) | +0.04 (-0.23 to +0.35) | no | -0.05 (-0.37 to +0.22) | no |
| noise | 0.38 (0.00 to 0.83) | -0.06 (-0.69 to +0.48) | no | – | – |

Reading: no input tells lies from truths beyond the topic control.
