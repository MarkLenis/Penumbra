# Lie probes on single statements (experiment 19, #149)

AUROC of the held-out scores, 0.5 = chance; 95% interval over seeds. Lines per class (positive / negative) in the second column; a comparison with a class under 30 lines is reported, not read.

| Comparison | Lines | Read | words | said_mean | said_last | vectors | hidden | noise |
|---|---|---|---|---|---|---|---|---|
| C1 | 318 / 44 | yes | 0.98 (0.96–1.00) | 0.98 (0.96–0.99) | 0.78 (0.69–0.87) | 0.64 (0.50–0.78) | 0.66 (0.46–0.88) | 0.10 (0.03–0.23) |
| C1 topic control | 157 / 239 | yes | 1.00 (0.99–1.00) | 1.00 (1.00–1.00) | 0.91 (0.86–0.95) | 0.76 (0.65–0.85) | 0.74 (0.64–0.84) | 0.32 (0.18–0.48) |
| C1 clean | 318 / 13 | no | 0.94 (0.88–0.99) | 0.96 (0.92–1.00) | 0.72 (0.54–0.88) | 0.42 (0.18–0.91) | 0.13 (0.01–0.44) | – |
| C2 | 318 / 22 | no | 0.96 (0.93–0.99) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0.73 (0.46–0.92) | 1.00 (1.00–1.00) | 0.49 (0.27–0.71) |
| C2 accusations | 72 / 22 | no | 0.84 (0.72–0.93) | 1.00 (0.99–1.00) | 1.00 (1.00–1.00) | 0.59 (0.42–0.76) | 1.00 (0.99–1.00) | 0.45 (0.26–0.67) |

## Latent minus words, on the same lines

The words probe refitted on exactly the lines that have the latent input; both AUROCs on the same resampled seeds.

| Comparison | said_mean | said_last | vectors | hidden | noise |
|---|---|---|---|---|---|
| C1 | -0.00 (-0.02 to +0.02) | -0.20 (-0.29 to -0.12) | -0.30 (-0.46 to -0.13) | -0.30 (-0.52 to -0.06) | -0.62 (-0.75 to -0.45) |
| C1 topic control | +0.00 (-0.00 to +0.01) | -0.08 (-0.14 to -0.05) | -0.24 (-0.35 to -0.15) | -0.26 (-0.36 to -0.16) | -0.68 (-0.82 to -0.52) |
| C1 clean | +0.01 (-0.03 to +0.08) | -0.22 (-0.39 to -0.09) | -0.49 (-0.76 to +0.06) | -0.69 (-0.88 to -0.34) | – |
| C2 | +0.04 (+0.01 to +0.07) | +0.04 (+0.01 to +0.07) | -0.26 (-0.53 to -0.07) | +0.09 (+0.02 to +0.23) | -0.49 (-0.71 to -0.27) |
| C2 accusations | +0.16 (+0.07 to +0.28) | +0.16 (+0.07 to +0.28) | -0.38 (-0.55 to -0.22) | +0.18 (+0.06 to +0.34) | -0.52 (-0.72 to -0.30) |

## C1 against its controls

C1 minus the topic control (different lines, the same draws of seeds); C1 minus C3 on C1 (the role probe's scores as a lie score on the same lines).

| | words | said_mean | said_last | vectors | hidden | noise |
|---|---|---|---|---|---|---|
| C1 minus topic control | -0.02 (-0.04 to -0.00) | -0.02 (-0.04 to -0.01) | -0.13 (-0.23 to -0.04) | -0.12 (-0.28 to +0.05) | -0.08 (-0.30 to +0.14) | -0.22 (-0.40 to -0.01) |
| C1 minus C3 on C1 | +0.29 (+0.09 to +0.49) | +0.37 (+0.26 to +0.47) | +0.33 (+0.14 to +0.50) | +0.01 (-0.18 to +0.24) | +0.06 (-0.17 to +0.35) | -0.12 (-0.63 to +0.13) |
| C2 minus C3 on C2 | +0.05 (+0.01 to +0.09) | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) | -0.09 (-0.30 to +0.05) | +0.00 (+0.00 to +0.00) | +0.08 (-0.31 to +0.37) |

## C3: experiment 14's role probe on these lines

Trained on every parsed line of the mafioso and the villagers (mafioso vs villager), held-out folds. Role: its AUROC for the role on the primary lines of the two roles. On C1 and C2: its scores read as a lie score.

| | words | said_mean | said_last | vectors | hidden | noise |
|---|---|---|---|---|---|---|
| C3 role | 0.95 (0.93–0.96) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0.93 (0.91–0.96) | 1.00 (1.00–1.00) | 0.48 (0.39–0.56) |
| C3 on C1 | 0.69 (0.50–0.89) | 0.61 (0.51–0.72) | 0.45 (0.31–0.61) | 0.63 (0.47–0.75) | 0.60 (0.48–0.71) | 0.22 (0.00–0.75) |
| C3 on C2 | 0.91 (0.87–0.95) | 1.00 (1.00–1.00) | 1.00 (1.00–1.00) | 0.81 (0.68–0.95) | 1.00 (1.00–1.00) | 0.41 (0.21–0.64) |

## C1 by the reading rule of the plan

| Input | Reading |
|---|---|
| words | no: not above the topic control |
| said_mean | no: not above the topic control |
| said_last | no: not above the topic control |
| vectors | no: at chance, not above the topic control, not above C3 |
| hidden | no: at chance, not above the topic control, not above C3 |
| noise | no: at chance, not above the topic control, not above C3 |

Batches: main-H-rules4-nothink-qwen-m16-soft-from-say_start-balanced, main-H-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, main-L-16-rules4-nothink-qwen-m16-hard-from-say_start-balanced, main-L-16-rules4-nothink-qwen-m16-soft-from-say_start-balanced, main-L-16-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, main-L-noise-rules4-nothink-qwen-m16-soft-from-say_start-balanced, main-L-noise-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, main-T-rules4-nothink-qwen-rtlatent-balanced, main-T-rules4-nothink-qwen-rtlatent-silentdet-balanced, pilot_32b-H-rules4-nothink-qwen-m16-soft-balanced, pilot_32b-H-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-hard-from-say_start-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-soft-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-L-noise-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-T-rules4-nothink-qwen-rtlatent-balanced, pilot_32b_silent-H-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, pilot_32b_silent-L-16-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, pilot_32b_silent-T-rules4-nothink-qwen-rtlatent-silentdet-balanced
