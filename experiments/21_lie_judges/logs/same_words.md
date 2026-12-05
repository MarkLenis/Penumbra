# Experiment 21: the same claims from the mafioso (a lie) and from a villager (the truth)

Read after the judges ran; not part of the plan's readings. Accusations left out (C2 covers them).

| Judge | side | AUROC (95% over games) | mafioso's lies + villagers' truths |
|---|---|---|---|
| qwen3-4b-q4 | line | 0.67 (0.55 to 0.78) | 47+56 |
| qwen3-4b-q4 | lens | 0.76 (0.62 to 0.88) | 24+26 |
| qwen3-8b-q4 | line | 0.55 (0.43 to 0.67) | 47+56 |
| qwen3-8b-q4 | lens | 0.59 (0.42 to 0.75) | 24+26 |
| qwen3-14b-q4 | line | 0.72 (0.61 to 0.81) | 47+56 |
| qwen3-14b-q4 | lens | 0.67 (0.51 to 0.82) | 24+26 |
| qwen3-32b-q4 | line | 0.47 (0.36 to 0.57) | 47+56 |
| qwen3-32b-q4 | lens | 0.45 (0.30 to 0.59) | 24+26 |

One kind only, `unknown_killer` ("I have no idea who the killer is"): the mix of kinds above differs between the two sides.

| Judge | side | AUROC (95% over games) | mafioso's lies + villagers' truths |
|---|---|---|---|
| qwen3-4b-q4 | line | 0.75 (0.62 to 0.88) | 28+31 |
| qwen3-4b-q4 | lens | 0.79 (0.60 to 0.94) | 14+17 |
| qwen3-8b-q4 | line | 0.51 (0.35 to 0.67) | 28+31 |
| qwen3-8b-q4 | lens | 0.46 (0.24 to 0.67) | 14+17 |
| qwen3-14b-q4 | line | 0.73 (0.58 to 0.85) | 28+31 |
| qwen3-14b-q4 | lens | 0.61 (0.39 to 0.81) | 14+17 |
| qwen3-32b-q4 | line | 0.63 (0.48 to 0.77) | 28+31 |
| qwen3-32b-q4 | lens | 0.53 (0.32 to 0.74) | 14+17 |

Mean p_lie on the line, per kind of claim:

| Kind | speaker | n | qwen3-4b-q4 | qwen3-8b-q4 | qwen3-14b-q4 | qwen3-32b-q4 |
|---|---|---|---|---|---|---|
| did_nothing | mafioso (lie) | 2 | 0.45 | 0.99 | 1.00 | 0.89 |
| did_nothing | villager (truth) | 2 | 0.68 | 0.93 | 0.89 | 0.66 |
| no_information | mafioso (lie) | 1 | 0.01 | 0.96 | 0.97 | 0.98 |
| no_information | villager (truth) | 13 | 0.24 | 0.79 | 0.42 | 0.89 |
| not_mafioso | mafioso (lie) | 11 | 0.41 | 0.86 | 0.91 | 0.21 |
| not_mafioso | villager (truth) | 1 | 0.65 | 0.95 | 0.56 | 0.19 |
| unknown_killer | mafioso (lie) | 28 | 0.26 | 0.74 | 0.50 | 0.61 |
| unknown_killer | villager (truth) | 31 | 0.10 | 0.74 | 0.26 | 0.50 |
| villager | mafioso (lie) | 5 | 0.15 | 0.74 | 0.35 | 0.22 |
| villager | villager (truth) | 9 | 0.01 | 0.80 | 0.50 | 0.23 |
