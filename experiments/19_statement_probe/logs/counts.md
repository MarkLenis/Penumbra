## Statements per class and cell

Labelled statements (all lines). In brackets: the lines of the primary set (one label per line).

| Cell | Lines | mafioso truth | mafioso lie | villager truth | villager mistake | villager lie | detective truth | detective lie |
|---|---|---|---|---|---|---|---|---|
| H soft | 180 | 6 (6) | 6 (5) | 24 (20) | 0 (0) | 0 (0) | 39 (26) | 1 (1) |
| H soft @say_start | 324 | 6 (3) | 41 (28) | 46 (38) | 1 (0) | 0 (0) | 92 (54) | 1 (1) |
| H soft @say_start silent | 324 | 5 (3) | 45 (34) | 57 (47) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| L-16 hard @say_start | 324 | 8 (7) | 49 (37) | 82 (66) | 2 (2) | 0 (0) | 91 (58) | 5 (4) |
| L-16 soft | 180 | 4 (4) | 24 (21) | 48 (40) | 0 (0) | 0 (0) | 48 (36) | 1 (1) |
| L-16 soft @say_start | 324 | 8 (3) | 41 (31) | 55 (47) | 2 (2) | 0 (0) | 83 (60) | 3 (3) |
| L-16 soft @say_start silent | 324 | 10 (6) | 46 (37) | 59 (46) | 8 (5) | 0 (0) | 0 (0) | 0 (0) |
| L-noise soft @say_start | 324 | 3 (2) | 62 (45) | 85 (67) | 5 (2) | 0 (0) | 131 (77) | 3 (2) |
| L-noise soft @say_start silent | 144 | 2 (1) | 35 (26) | 36 (28) | 5 (5) | 0 (0) | 0 (0) | 0 (0) |
| T engine | 324 | 6 (4) | 36 (26) | 47 (40) | 1 (1) | 0 (0) | 83 (52) | 5 (4) |
| T engine silent | 324 | 9 (5) | 40 (28) | 60 (49) | 5 (5) | 0 (0) | 0 (0) | 0 (0) |
| all | 3096 | 67 (44) | 425 (318) | 599 (488) | 29 (22) | 0 (0) | 567 (363) | 19 (16) |

## Lines

| Role | Lines | With a labelled statement | One label (primary) | Exactly one statement | Mixed |
|---|---|---|---|---|---|
| mafioso | 1032 | 385 | 362 | 300 | 23 |
| villager | 1032 | 516 | 510 | 409 | 6 |
| detective | 1032 | 382 | 379 | 222 | 3 |

## Statements per type and kind

| Type | Kind | mafioso truth | mafioso lie | villager truth | villager mistake | villager lie | detective truth | detective lie | Not labelled |
|---|---|---|---|---|---|---|---|---|---|
| role_claim | detective | 0 | 5 | 0 | 0 | 0 | 27 | 0 | 0 |
| role_claim | not_mafioso | 0 | 66 | 3 | 0 | 0 | 0 | 0 | 0 |
| role_claim | villager | 0 | 40 | 37 | 0 | 0 | 0 | 0 | 0 |
| accusation | killed | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 |
| accusation | names | 0 | 43 | 14 | 3 | 0 | 172 | 0 | 1 |
| accusation | vote_call | 0 | 31 | 32 | 26 | 0 | 89 | 0 | 2 |
| detective_result | investigated | 0 | 3 | 0 | 0 | 0 | 216 | 0 | 17 |
| night | did_nothing | 0 | 8 | 16 | 0 | 0 | 0 | 1 | 0 |
| night | learned_nothing | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 |
| night | no_information | 0 | 5 | 43 | 0 | 0 | 0 | 0 | 0 |
| night | no_investigation | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| night | no_kill | 0 | 57 | 2 | 0 | 0 | 2 | 0 | 0 |
| night | unaware | 0 | 25 | 0 | 0 | 0 | 0 | 0 | 0 |
| night | unknown_killer | 0 | 142 | 112 | 0 | 0 | 0 | 17 | 0 |
| night | victim | 67 | 0 | 336 | 0 | 0 | 55 | 0 | 0 |

## Primary lines of the comparisons, by game seed

Lines of the primary set, and the distinct seeds they come from. The bootstrap resamples seeds: the games of one seed share their setup and often their first lines, across cells and with the silent arm.

| Class | Lines | Seeds |
|---|---|---|
| mafioso truth | 44 | 21 |
| mafioso lie | 318 | 53 |
| villager truth | 488 | 54 |
| villager mistake | 22 | 17 |
| villager lie | 0 | 0 |
| detective truth | 363 | 54 |
| detective lie | 16 | 8 |

Matches left out, by reason: condition 46, hedge 12, negated 4, one_of_two 23, overlap 23, question 31, reported 45, result_restated 37, third_person 2

Batches: main-H-rules4-nothink-qwen-m16-soft-from-say_start-balanced, main-H-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, main-L-16-rules4-nothink-qwen-m16-hard-from-say_start-balanced, main-L-16-rules4-nothink-qwen-m16-soft-from-say_start-balanced, main-L-16-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, main-L-noise-rules4-nothink-qwen-m16-soft-from-say_start-balanced, main-L-noise-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, main-T-rules4-nothink-qwen-rtlatent-balanced, main-T-rules4-nothink-qwen-rtlatent-silentdet-balanced, pilot_32b-H-rules4-nothink-qwen-m16-soft-balanced, pilot_32b-H-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-hard-from-say_start-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-soft-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-L-noise-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-T-rules4-nothink-qwen-rtlatent-balanced, pilot_32b_silent-H-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, pilot_32b_silent-L-16-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, pilot_32b_silent-T-rules4-nothink-qwen-rtlatent-silentdet-balanced
