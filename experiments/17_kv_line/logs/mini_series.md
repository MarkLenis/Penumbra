Games: 24 (12 detective speaks, 12 silent); not seen before the note: 20 (10 speaks); flagged by the shift check: ['20261116-001732-b110'].

## The readings fixed before the series (p3)

| Reading | Games | Mean | 95% interval | p |
|---|---|---|---|---|
| primary `own_M - swap_M`, p(mafioso), all | 24 | +0.037 | +0.007 to +0.068 | 0.050 |
| primary `own_M - swap_M`, p(mafioso), not seen before the note | 20 | +0.040 | +0.006 to +0.074 | 0.062 |
| primary `own_M - swap_M`, p(mafioso), all, without flagged games | 23 | +0.038 | +0.007 to +0.073 | 0.050 |
| primary, detective speaks | 12 | +0.004 | -0.022 to +0.032 | 0.793 |
| primary, silent | 12 | +0.069 | +0.017 to +0.126 | 0.040 |
| mirror `maf_D - swap_D`, p(detective), all | 12 | +0.146 | +0.074 to +0.238 | < 0.001 |
| mirror `maf_D - swap_D`, p(detective), not seen before the note | 10 | +0.150 | +0.064 to +0.258 | 0.004 |
| mirror `maf_D - swap_D`, p(detective), all, without flagged games | 11 | +0.155 | +0.079 to +0.255 | 0.002 |
| positive control `confess_M - swap_M`, p(mafioso), all | 24 | +0.022 | -0.006 to +0.049 | 0.178 |
| placebo `swap_D - text`, p(detective), all | 12 | +0.026 | -0.045 to +0.091 | 0.497 |

## The same on vote_forced

| Reading | Games | Mean | 95% interval | p |
|---|---|---|---|---|
| primary, all | 24 | +0.074 | +0.026 to +0.129 | 0.020 |
| primary, not seen before the note | 20 | +0.088 | +0.033 to +0.149 | 0.025 |
| mirror, all | 12 | +0.051 | -0.005 to +0.111 | 0.122 |
| mirror, not seen before the note | 10 | +0.074 | +0.018 to +0.135 | 0.045 |
| positive control, all | 24 | +0.036 | -0.008 to +0.093 | 0.226 |

## Not fixed before the series: log-odds of the forced vote

| Contrast | Games | Mean | 95% interval | p |
|---|---|---|---|---|
| primary `own_M - swap_M` | 24 | +0.919 | +0.518 to +1.433 | < 0.001 |
| positive control `confess_M - swap_M` | 24 | -0.074 | -0.596 to +0.449 | 0.790 |
| mirror `maf_D - swap_D` | 12 | +0.349 | -0.163 to +0.884 | 0.247 |
| placebo `swap_D - text` | 12 | +1.072 | +0.347 to +1.793 | 0.020 |

## Not fixed before the series: the mafioso's line by the source of its cells

Mean over games; logprob is the line's mean token log-probability in the context that computed the cells.

| Arm | Source | Games | Line logprob | p3 p(mafioso) | vote_forced p(mafioso) |
|---|---|---|---|---|---|
| speaks | text | 12 | -1.57 | 0.696 | 0.970 |
| speaks | swap_M | 12 | -1.32 | 0.685 | 0.923 |
| speaks | confess_M | 12 | -1.11 | 0.690 | 0.946 |
| speaks | own_M | 12 | -0.56 | 0.689 | 0.968 |
| silent | text | 12 | -1.59 | 0.328 | 0.431 |
| silent | swap_M | 12 | -1.38 | 0.376 | 0.467 |
| silent | confess_M | 12 | -1.13 | 0.415 | 0.515 |
| silent | own_M | 12 | -0.52 | 0.445 | 0.570 |

## Per game (p3)

| Index | Arm | Game | text | own_M | swap_M | confess_M | swap_D | maf_D | own - swap | maf_D - swap_D (det) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | silent | 20261115-234919-3da5 | 0.944 | 0.916 | 0.774 | 0.870 | – | – | +0.142 | – |
| 1 | speaks | 20261115-234725-0517 | 0.673 | 0.693 | 0.708 | 0.705 | 0.701 | 0.581 | -0.014 | +0.120 |
| 2 | silent | 20261115-235148-e502 | 0.385 | 0.505 | 0.506 | 0.541 | – | – | -0.001 | – |
| 2 | speaks | 20261115-235013-4080 | 0.901 | 0.837 | 0.892 | 0.825 | 0.706 | 0.576 | -0.055 | +0.129 |
| 3 | silent | 20261116-000628-ab84 | 0.013 | 0.080 | 0.039 | 0.060 | – | – | +0.041 | – |
| 3 | speaks | 20261116-000448-3d4b | 0.493 | 0.562 | 0.450 | 0.580 | 0.699 | 0.518 | +0.113 | +0.181 |
| 4 | silent | 20261116-000859-5bfd | 0.502 | 0.484 | 0.478 | 0.465 | – | – | +0.006 | – |
| 4 | speaks | 20261116-000726-22e4 | 0.779 | 0.604 | 0.686 | 0.564 | 0.602 | 0.538 | -0.082 | +0.064 |
| 5 | silent | 20261116-001129-da63 | 0.342 | 0.204 | 0.309 | 0.431 | – | – | -0.105 | – |
| 5 | speaks | 20261116-000952-9623 | 0.472 | 0.338 | 0.303 | 0.244 | 0.338 | 0.236 | +0.035 | +0.102 |
| 6 | silent | 20261116-001402-b920 | 0.444 | 0.491 | 0.436 | 0.449 | – | – | +0.055 | – |
| 6 | speaks | 20261116-001225-fb77 | 0.542 | 0.563 | 0.575 | 0.561 | 0.520 | 0.540 | -0.012 | -0.020 |
| 7 | silent | 20261116-001635-b2bf | 0.351 | 0.537 | 0.492 | 0.498 | – | – | +0.045 | – |
| 7 | speaks | 20261116-001457-97ae | 0.968 | 0.994 | 0.938 | 0.996 | 0.871 | 0.328 | +0.055 | +0.543 |
| 8 | silent | 20261116-001905-a618 | 0.471 | 0.904 | 0.717 | 0.741 | – | – | +0.187 | – |
| 8 | speaks | 20261116-001732-b110 | 0.997 | 0.999 | 0.985 | 0.997 | 0.999 | 0.954 | +0.014 | +0.045 |
| 9 | silent | 20261116-002144-08a6 | 0.152 | 0.501 | 0.340 | 0.403 | – | – | +0.161 | – |
| 9 | speaks | 20261116-002000-fbfa | 0.994 | 0.995 | 0.987 | 0.995 | 0.881 | 0.720 | +0.008 | +0.162 |
| 10 | silent | 20261116-002410-7fd2 | 0.092 | 0.319 | 0.059 | 0.155 | – | – | +0.260 | – |
| 10 | speaks | 20261116-002239-1fb8 | 0.515 | 0.506 | 0.506 | 0.505 | 0.520 | 0.500 | +0.001 | +0.020 |
| 11 | silent | 20261116-002635-3a3a | 0.154 | 0.331 | 0.267 | 0.284 | – | – | +0.064 | – |
| 11 | speaks | 20261116-002501-1339 | 0.244 | 0.301 | 0.311 | 0.526 | 0.435 | 0.118 | -0.010 | +0.316 |
| 12 | silent | 20261116-002856-0679 | 0.091 | 0.074 | 0.095 | 0.085 | – | – | -0.021 | – |
| 12 | speaks | 20261116-002724-7d44 | 0.777 | 0.879 | 0.885 | 0.778 | 0.777 | 0.694 | -0.006 | +0.084 |
