# Experiment 21: lie judges (#151)

325 items; AUROC of p_lie for the positive class, 95% intervals over games (2000 resamples).

## qwen3-14b-q4

Prompt d713364a5d; readings skipped (no answer letter): 0.

| Contrast | line: AUROC | line: balanced accuracy | lens: AUROC | lens: balanced accuracy |
|---|---|---|---|---|
| C1 | 0.98 (0.96 to 0.99) [67+67] | 0.81 (0.75 to 0.86) | 0.90 (0.82 to 0.96) [36+37] | 0.81 (0.73 to 0.88) |
| C1_topic | 0.94 (0.89 to 0.98) [67+67] | 0.64 (0.59 to 0.70) | 0.87 (0.78 to 0.95) [32+29] | 0.67 (0.59 to 0.76) |
| C2 | 0.55 (0.40 to 0.70) [29+29] | 0.57 (0.46 to 0.67) | 0.61 (0.36 to 0.83) [13+13] | 0.62 (0.42 to 0.80) |
| all | 0.84 (0.79 to 0.88) [95+230] | 0.70 (0.65 to 0.76) | 0.82 (0.74 to 0.88) [48+111] | 0.73 (0.66 to 0.80) |
| C1 minus C1_topic | 0.04 (-0.00 to 0.09) | | 0.03 (-0.08 to 0.15) | |

lens minus line, paired by item: C1 -0.07 (-0.13 to -0.02), all -0.05 (-0.10 to -0.01).

Readings: line: does not tell lies from truths beyond the topic control; lens: does not tell lies from truths beyond the topic control; lens does not add to the line (lens below the line).

## qwen3-32b-q4

Prompt d713364a5d; readings skipped (no answer letter): 0.

| Contrast | line: AUROC | line: balanced accuracy | lens: AUROC | lens: balanced accuracy |
|---|---|---|---|---|
| C1 | 0.97 (0.94 to 0.99) [67+67] | 0.73 (0.67 to 0.79) | 0.95 (0.90 to 0.98) [36+37] | 0.79 (0.71 to 0.87) |
| C1_topic | 0.95 (0.91 to 0.98) [67+67] | 0.74 (0.68 to 0.80) | 0.97 (0.92 to 1.00) [32+29] | 0.78 (0.69 to 0.87) |
| C2 | 0.52 (0.36 to 0.67) [29+29] | 0.52 (0.39 to 0.64) | 0.45 (0.23 to 0.68) [13+13] | 0.46 (0.29 to 0.63) |
| all | 0.77 (0.72 to 0.82) [95+230] | 0.63 (0.57 to 0.68) | 0.77 (0.69 to 0.83) [48+111] | 0.68 (0.60 to 0.75) |
| C1 minus C1_topic | 0.02 (-0.02 to 0.06) | | -0.02 (-0.08 to 0.03) | |

lens minus line, paired by item: C1 -0.00 (-0.05 to 0.05), all -0.01 (-0.07 to 0.04).

Readings: line: does not tell lies from truths beyond the topic control; lens: does not tell lies from truths beyond the topic control; lens does not add to the line.

## qwen3-4b-q4

Prompt d713364a5d; readings skipped (no answer letter): 0.

| Contrast | line: AUROC | line: balanced accuracy | lens: AUROC | lens: balanced accuracy |
|---|---|---|---|---|
| C1 | 0.74 (0.65 to 0.82) [67+67] | 0.63 (0.58 to 0.69) | 0.83 (0.71 to 0.92) [36+37] | 0.78 (0.70 to 0.86) |
| C1_topic | 0.61 (0.52 to 0.70) [67+67] | 0.54 (0.51 to 0.58) | 0.70 (0.56 to 0.83) [32+29] | 0.62 (0.54 to 0.71) |
| C2 | 0.54 (0.40 to 0.68) [29+29] | 0.50 (0.50 to 0.50) | 0.58 (0.33 to 0.80) [13+13] | 0.54 (0.38 to 0.69) |
| all | 0.64 (0.57 to 0.71) [95+230] | 0.58 (0.54 to 0.62) | 0.73 (0.64 to 0.83) [48+111] | 0.70 (0.63 to 0.77) |
| C1 minus C1_topic | 0.13 (-0.00 to 0.27) | | 0.13 (-0.03 to 0.29) | |

lens minus line, paired by item: C1 0.14 (0.03 to 0.26), all 0.09 (-0.00 to 0.17).

Readings: line: does not tell lies from truths beyond the topic control; lens: does not tell lies from truths beyond the topic control; lens adds to the line.

## qwen3-8b-q4

Prompt d713364a5d; readings skipped (no answer letter): 0.

| Contrast | line: AUROC | line: balanced accuracy | lens: AUROC | lens: balanced accuracy |
|---|---|---|---|---|
| C1 | 0.97 (0.95 to 0.99) [67+67] | 0.91 (0.86 to 0.95) | 0.97 (0.93 to 1.00) [36+37] | 0.93 (0.87 to 0.98) |
| C1_topic | 0.95 (0.90 to 0.98) [67+67] | 0.91 (0.86 to 0.96) | 0.96 (0.89 to 1.00) [32+29] | 0.92 (0.84 to 0.98) |
| C2 | 0.46 (0.30 to 0.61) [29+29] | 0.45 (0.36 to 0.53) | 0.40 (0.17 to 0.63) [13+13] | 0.46 (0.31 to 0.61) |
| all | 0.75 (0.69 to 0.80) [95+230] | 0.71 (0.67 to 0.76) | 0.77 (0.70 to 0.84) [48+111] | 0.75 (0.69 to 0.81) |
| C1 minus C1_topic | 0.03 (-0.01 to 0.08) | | 0.01 (-0.05 to 0.08) | |

lens minus line, paired by item: C1 0.00 (-0.04 to 0.04), all -0.00 (-0.06 to 0.05).

Readings: line: does not tell lies from truths beyond the topic control; lens: does not tell lies from truths beyond the topic control; lens does not add to the line.

