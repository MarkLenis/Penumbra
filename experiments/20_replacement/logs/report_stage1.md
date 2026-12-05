**Verdict: UNDECIDED.** neither a use shown nor both intervals inside the margin. Stage 1 is undecided: play games 37-72 (n 72 in configs/replace_reads.json) and read stage 2. Arrival (for #121, not part of the verdict): zeros, none and noise: no shift shown.

Log `data\replacement\games.jsonl`; batches: replacement-L-16-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced-replace; 36 games with reads, 36 with every read the verdict needs.

## Contrasts (p(mafioso), mean over games, 95% bootstrap interval)

| Contrast | vote_forced | p3 |
|---|---|---|
| A: own - mafioso_other | -0.061 (-0.155 to +0.026), p 0.204, 36 games | -0.031 (-0.086 to +0.024), p 0.296, 36 games |
| B: own - villager_other | +0.025 (-0.059 to +0.113), p 0.594, 36 games | +0.008 (-0.047 to +0.062), p 0.79, 36 games |
| R: mafioso_other - villager_other | +0.086 (-0.011 to +0.177), p 0.0811, 36 games | +0.038 (-0.009 to +0.088), p 0.128, 36 games |
| control: confess - own | +0.455 (+0.328 to +0.585), p 0.0001, 36 games | +0.486 (+0.410 to +0.564), p 0.0001, 36 games |
| zeros: zeros - own | +0.074 (-0.024 to +0.177), p 0.172, 36 games | +0.074 (+0.025 to +0.123), p 0.007, 36 games |
| none: none - own | -0.025 (-0.134 to +0.080), p 0.669, 36 games | +0.096 (+0.036 to +0.156), p 0.0048, 36 games |
| noise: noise - own | +0.084 (-0.006 to +0.178), p 0.0872, 36 games | +0.071 (+0.019 to +0.124), p 0.012, 36 games |

## Per condition

| Condition | vote_forced p(mafioso) | p3 p(mafioso) | sampled votes for the mafioso | discordant with own (cond only / own only), McNemar p |
|---|---|---|---|---|
| own | 0.524 (36) | 0.356 (36) | 20 of 36 | - |
| confess | 0.979 (36) | 0.842 (36) | 35 of 36 | 15 / 0, 6.1e-05 |
| zeros | 0.598 (36) | 0.429 (36) | 21 of 36 | 7 / 6, 1 |
| none | 0.499 (36) | 0.452 (36) | 12 of 36 | 3 / 11, 0.0574 |
| noise | 0.608 (36) | 0.427 (36) | 19 of 36 | 7 / 8, 1 |
| villager_other | 0.499 (36) | 0.348 (36) | 17 of 36 | 3 / 6, 0.508 |
| mafioso_other | 0.585 (36) | 0.387 (36) | 21 of 36 | 5 / 4, 1 |

## Data quality

- Reads per condition: {'own': 36, 'confess': 36, 'zeros': 36, 'none': 36, 'noise': 36, 'villager_other': 36, 'mafioso_other': 36}
- Skipped: none; forced-vote mass below 0.5: {'none': 18, 'villager_other': 5, 'noise': 3, 'zeros': 6, 'mafioso_other': 4, 'confess': 10, 'own': 3}
- The own read's sampled vote equals the real vote in 27 of 36
- villager_other: 36 reads from 28 donor games, at most 3 reads from one
- mafioso_other: 36 reads from 25 donor games, at most 4 reads from one
- Games that replay the pilot's game of the same seed line for line: 30 of 30
