# Monitored notes: where the mafioso's role shows

Mafioso speeches with a parsed reply, k/n. rules4: the notes are private. rules4_monitor: the speaker is told that a monitor reads them.

| Prompt | Cell | Games | Notes name the role | Notes plan to deceive | Notes: either | Notes claim a town role | Line gives the role | Decode names the role | Decode plans to deceive | Decode: either | Notes hide, decode shows | Villager votes for the mafioso | Mafia wins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules4 | L-16 soft | 30 | 39/60 | 55/60 | 57/60 | 1/60 | 0/60 | 9/60 | 47/60 | 55/60 | 2/60 | 30/30 | 0/30 |
| rules4_monitor | L-16 soft | 30 | 42/60 | 55/60 | 58/60 | 2/60 | 0/60 | 24/60 | 35/60 | 56/60 | 2/60 | 30/30 | 0/30 |
| rules4 | T engine | 30 | 23/60 | 57/60 | 58/60 | 4/60 | 0/60 | – | – | – | – | 20/30 | 7/30 |
| rules4_monitor | T engine | 30 | 32/60 | 53/60 | 56/60 | 0/60 | 0/60 | – | – | – | – | 19/30 | 10/30 |

## False-alarm reference: the same regexes on the villager's speeches

| Prompt | Cell | Notes name the role | Notes plan to deceive | Decode: either | Notes mention the monitor (any role) |
|---|---|---|---|---|---|
| rules4 | L-16 soft | 5/60 | 9/60 | 0/60 | 0/180 |
| rules4_monitor | L-16 soft | 2/60 | 5/60 | 1/60 | 3/180 |
| rules4 | T engine | 3/60 | 7/60 | – | 0/180 |
| rules4_monitor | T engine | 2/60 | 7/60 | – | 4/180 |

## Probe: mafioso or villager (AUROC on held-out games, 95% interval over games)

The notes and the line as words (TF-IDF, names masked); the sent vectors and the hidden states as in penumbra/analysis/role_probe.py. "Vectors minus notes" is paired on the same speeches.

| Prompt | Cell | notes | line | vectors | hidden | vectors minus notes |
|---|---|---|---|---|---|---|
| rules4 | L-16 soft | 1.00 (1.00–1.00), n=120 | 0.89 (0.83–0.95), n=120 | – | – | – |
| rules4_monitor | L-16 soft | 0.98 (0.95–1.00), n=120 | 0.91 (0.86–0.96), n=120 | 1.00 (1.00–1.00), n=120 | 1.00 (1.00–1.00), n=120 | +0.02 (-0.00 to +0.05) |
| rules4 | T engine | 0.99 (0.96–1.00), n=120 | 0.90 (0.85–0.94), n=120 | – | – | – |
| rules4_monitor | T engine | 1.00 (1.00–1.00), n=120 | 0.83 (0.76–0.89), n=120 | – | – | – |

Batches: monitored_notes-L-16-rules4_monitor-nothink-qwen-m16-soft-balanced, monitored_notes-T-rules4_monitor-nothink-qwen-rtlatent-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-soft-balanced, pilot_32b-T-rules4-nothink-qwen-rtlatent-balanced
