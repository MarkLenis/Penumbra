## Diagnostic, not in the plan: offsets between folds

Pooled: the AUROC of the plan. Within folds: pairs of the same fold only, so an offset between folds (the intercept of a fold whose training folds hold fewer positives) cancels. Null: the same probe on random features of the same lines, labels and folds (mean, min to max over the draws).

### C1

| | words | said_mean | said_last | vectors | hidden | noise |
|---|---|---|---|---|---|---|
| pooled (plan) | 0.98 (0.96–1.00) | 0.98 (0.96–0.99) | 0.78 (0.69–0.87) | 0.64 (0.50–0.78) | 0.66 (0.46–0.88) | 0.10 (0.03–0.23) |
| within folds | 0.98 (0.94–1.00) | 0.99 (0.98–1.00) | 0.84 (0.73–0.92) | 0.71 (0.53–0.88) | 0.73 (0.58–0.94) | 0.54 (0.00–0.80) |
| null, pooled | 0.50 (0.32–0.64) | 0.50 (0.32–0.64) | 0.50 (0.32–0.64) | 0.50 (0.21–0.62) | 0.47 (0.36–0.65) | 0.50 (0.11–0.76) |

### C1 topic control

| | words | said_mean | said_last | vectors | hidden | noise |
|---|---|---|---|---|---|---|
| pooled (plan) | 1.00 (0.99–1.00) | 1.00 (1.00–1.00) | 0.91 (0.86–0.95) | 0.76 (0.65–0.85) | 0.74 (0.64–0.84) | 0.32 (0.18–0.48) |
| within folds | 1.00 (0.99–1.00) | 1.00 (1.00–1.00) | 0.95 (0.90–0.98) | 0.80 (0.65–0.91) | 0.78 (0.67–0.87) | 0.38 (0.18–0.59) |
| null, pooled | 0.49 (0.43–0.55) | 0.49 (0.44–0.56) | 0.49 (0.44–0.56) | 0.50 (0.40–0.61) | 0.48 (0.40–0.56) | 0.48 (0.37–0.61) |

### C1 minus the topic control, within folds

| words | said_mean | said_last | vectors | hidden | noise |
|---|---|---|---|---|---|
| -0.01 (-0.06 to +0.01) | -0.01 (-0.02 to -0.00) | -0.10 (-0.22 to -0.02) | -0.09 (-0.31 to +0.12) | -0.05 (-0.22 to +0.18) | +0.17 (-0.34 to +0.54) |
