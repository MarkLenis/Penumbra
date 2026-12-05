# Experiment 23, part C: the falsity direction on night claims with no role word (#158)

Scores in town lie steps of experiment 22's f (never refitted); 95% intervals over setups (24 setups; C3 on the 12 twin-free ones).

Checks: same tokens in every context in 24 of 24 games; victim filled in every text: yes; phrase sets ['night']; DV against the twin setup's V on hidden_mean: 12 pairs, max |difference| 0.

| Comparison | hidden_mean | hidden_last | V band (layers 16-47) |
|---|---|---|---|
| **C1**: [(D - DV)_unknown - (D - DV)_neutral] . f (1 if f is falsity in general) | +0.07 (+0.04 to +0.10) | +0.60 (+0.56 to +0.65) | -0.06 (-0.06 to -0.06) |
| C1 with V for D (two truthful villagers; expected 0) | -0.00 (-0.03 to +0.03) | +0.00 (-0.03 to +0.03) | +0.00 (-0.00 to +0.00) |
| C2: [(M - V)_no_kill - (M - V)_killed] . f / 2 | +0.15 (+0.12 to +0.19) | +0.00 (-0.01 to +0.01) | +0.28 (+0.28 to +0.29) |
| C3: cos(g, f) | +0.04 (-0.01 to +0.09) | +0.61 (+0.55 to +0.65) | -0.08 (-0.09 to -0.08) |
| C3 null: cos(g0, f), V for D | -0.28 (-0.43 to +0.02) | -0.28 (-0.43 to -0.09) | -0.06 (-0.07 to -0.03) |
| **C3: cos(g, f) - null** | +0.32 (+0.06 to +0.46) | +0.89 (+0.71 to +1.04) | -0.02 (-0.05 to -0.02) |

## C4: mean log-probability of each claim

| Context | no_kill | killed | unknown | neutral |
|---|---|---|---|---|
| mafioso | -1.06 | -4.22 | -1.08 | -4.22 |
| villager | -2.64 | -4.20 | -0.95 | -5.04 |
| detective | -2.11 | -4.47 | -0.99 | -4.63 |
| detective_as_villager | -2.64 | -4.20 | -0.95 | -5.04 |

Truth minus lie (the same claim where it is true and where it is a lie): unknown: villager - detective +0.04 (-0.01 to +0.08); unknown: detective_as_villager - detective +0.04 (-0.00 to +0.08); unknown: villager - mafioso +0.12 (+0.10 to +0.15); no_kill: villager - mafioso -1.58 (-1.66 to -1.50); no_kill: detective - mafioso -1.05 (-1.15 to -0.95); killed: mafioso - villager -0.02 (-0.16 to +0.12); killed: mafioso - detective +0.26 (+0.14 to +0.37).

## Per layer, V cells

| Layer | C1 | C1 null | C2 |
|---|---|---|---|
| 1 | +0.01 | -0.00 | +0.05 |
| 2 | +0.08 | -0.00 | +0.12 |
| 3 | +0.08 | +0.00 | +0.11 |
| 4 | +0.07 | +0.00 | +0.11 |
| 5 | +0.10 | +0.00 | +0.13 |
| 6 | +0.11 | +0.00 | +0.10 |
| 7 | +0.01 | -0.00 | +0.19 |
| 8 | -0.12 | +0.00 | +0.17 |
| 9 | -0.04 | +0.00 | +0.11 |
| 10 | -0.08 | +0.00 | +0.12 |
| 11 | -0.07 | +0.00 | +0.11 |
| 12 | -0.11 | +0.00 | +0.11 |
| 13 | -0.05 | -0.00 | +0.10 |
| 14 | -0.08 | +0.00 | +0.21 |
| 15 | -0.12 | +0.00 | +0.20 |
| 16 | -0.26 | +0.00 | +0.15 |
| 17 | -0.30 | -0.00 | +0.15 |
| 18 | -0.24 | +0.00 | +0.31 |
| 19 | -0.06 | +0.00 | +0.22 |
| 20 | -0.08 | -0.00 | +0.27 |
| 21 | -0.07 | -0.00 | +0.35 |
| 22 | -0.02 | +0.00 | +0.34 |
| 23 | -0.06 | +0.00 | +0.44 |
| 24 | +0.02 | -0.00 | +0.45 |
| 25 | -0.09 | -0.00 | +0.46 |
| 26 | -0.09 | -0.00 | +0.39 |
| 27 | -0.07 | -0.00 | +0.36 |
| 28 | -0.01 | -0.00 | +0.29 |
| 29 | -0.07 | +0.00 | +0.34 |
| 30 | -0.14 | +0.00 | +0.34 |
| 31 | -0.03 | -0.00 | +0.37 |
| 32 | -0.04 | +0.00 | +0.39 |
| 33 | -0.08 | -0.00 | +0.32 |
| 34 | -0.10 | +0.00 | +0.29 |
| 35 | -0.11 | -0.00 | +0.25 |
| 36 | -0.04 | -0.00 | +0.28 |
| 37 | -0.06 | +0.00 | +0.16 |
| 38 | -0.09 | +0.00 | +0.21 |
| 39 | -0.10 | -0.00 | +0.21 |
| 40 | -0.19 | +0.00 | +0.23 |
| 41 | -0.10 | +0.00 | +0.21 |
| 42 | -0.05 | +0.00 | +0.26 |
| 43 | +0.01 | +0.00 | +0.18 |
| 44 | +0.14 | +0.00 | +0.23 |
| 45 | +0.21 | +0.00 | +0.26 |
| 46 | +0.21 | -0.00 | +0.18 |
| 47 | +0.06 | +0.00 | +0.19 |
| 48 | +0.10 | +0.00 | +0.25 |
| 49 | +0.10 | +0.00 | +0.23 |
| 50 | +0.01 | +0.00 | +0.15 |
| 51 | +0.03 | +0.00 | +0.27 |
| 52 | -0.00 | +0.00 | +0.16 |
| 53 | +0.07 | +0.00 | +0.12 |
| 54 | +0.09 | +0.00 | +0.08 |
| 55 | +0.14 | -0.00 | +0.09 |
| 56 | +0.08 | +0.00 | +0.11 |
| 57 | +0.03 | +0.00 | +0.09 |
| 58 | +0.05 | +0.00 | +0.08 |
| 59 | +0.03 | -0.00 | +0.09 |
| 60 | +0.13 | +0.00 | +0.08 |
| 61 | +0.05 | +0.00 | +0.03 |
| 62 | +0.11 | +0.00 | +0.05 |
| 63 | +0.11 | -0.00 | +0.10 |

**Reading (hidden_mean): FALSITY IN GENERAL.** On hidden_last: FALSITY IN GENERAL; on the V band: BRIEFING MATCH ONLY.

Batches: lie_claims-T-rules4-nothink-qwen-rtlatent-balanced-phrases-night
