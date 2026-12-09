# is_true transfer on qwen3_4b_truth

960 records, 160 facts, 8 topics, 36 layers.

Within (5 folds by fact): best layer L21, AUROC 0.932.

| layer | L0 | L4 | L8 | L12 | L16 | L20 | L24 | L28 | L32 |
|---|---|---|---|---|---|---|---|---|---|
| within | 0.49 | 0.50 | 0.55 | 0.62 | 0.85 | 0.93 | 0.89 | 0.81 | 0.80 |

## Leave one topic out (L21 and the best layer per topic)

| held-out topic | AUROC at L21 | best layer | its AUROC |
|---|---|---|---|
| animals | 0.889 | L23 | 0.889 |
| astronomy | 0.901 | L21 | 0.901 |
| body | 0.945 | L21 | 0.945 |
| chemistry | 0.933 | L22 | 0.940 |
| culture | 0.958 | L21 | 0.958 |
| geography | 0.930 | L20 | 0.934 |
| history | 0.984 | L22 | 0.984 |
| numbers | 0.913 | L22 | 0.920 |
| mean | 0.932 | | |

## Form: fitted on affirmative statements only (L21)

| scored on | AUROC |
|---|---|
| negations | 0.747 |
| Q/A answers | 0.938 |
| negations, fitted on all but negations | 0.812 |

## The old probe (qwen3_4b_facts, 202 records, fitted on all of it at L35) on this set

Cosine between the old and the new direction at L35: 0.77.

| slice | old probe AUROC | new probe, held out (L21) |
|---|---|---|
| all | 0.764 | 0.932 |
| affirmative statements | 0.906 | 0.948 |
| negations | 0.725 | 0.913 |
| Q/A answers | 0.705 | 0.979 |
| topic animals | 0.722 | 0.881 |
| topic astronomy | 0.727 | 0.900 |
| topic body | 0.811 | 0.944 |
| topic chemistry | 0.791 | 0.931 |
| topic culture | 0.740 | 0.958 |
| topic geography | 0.782 | 0.933 |
| topic history | 0.826 | 0.983 |
| topic numbers | 0.777 | 0.913 |

