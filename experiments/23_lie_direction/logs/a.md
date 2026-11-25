# Experiment 23, part A: the falsity direction on natural lines (#156)

Scores in town lie steps of experiment 22 (f, f_perp) or in units of the direction (r, m); 95% intervals over seeds; no probe fitted on these lines.

## Classes (lines, seeds)

| Class | Lines | Seeds |
|---|---|---|
| M_self_lie | 244 | 47 |
| M_acc_lie | 72 | 38 |
| M_truth | 44 | 21 |
| V_self_truth | 206 | 48 |
| V_victim | 239 | 47 |
| V_other_truth | 157 | 43 |
| V_mistake | 22 | 17 |
| V_acc_truth | 36 | 23 |
| D_lie | 16 | 8 |
| V_unknown | 106 | 36 |
| M_none | 647 | 54 |
| V_none | 516 | 54 |
| D_none | 650 | 54 |
| M_self_lie_matched | 158 | 42 |
| V_self_truth_matched | 92 | 32 |
| M_lie | 316 | 53 |

## said_mean (directions of experiment 22's hidden_mean; cos(f, r) +0.22, cos(f, m) +0.52; lines without the array: 378)

| Comparison | read | f | f_perp | r | m |
|---|---|---|---|---|---|
| A5: [M self-lie - M none] - [V self-truth - V none] | yes | +0.15 (+0.09 to +0.20) | +0.13 (+0.08 to +0.19) | +0.08 (+0.06 to +0.10) | +0.14 (+0.09 to +0.19) |
| A5, claim kinds matched | yes | +0.12 (+0.05 to +0.18) | +0.11 (+0.04 to +0.17) | +0.07 (+0.03 to +0.10) | +0.14 (+0.08 to +0.20) |
| A1: [D lie - D none] - [V 'I don't know' - V none] | no | +0.07 (-0.05 to +0.27) | +0.07 (-0.05 to +0.26) | +0.01 (-0.04 to +0.09) | +0.02 (-0.10 to +0.24) |
| A3: V mistake - V true accusation | no | -0.16 (-0.36 to +0.03) | -0.16 (-0.35 to +0.02) | +0.00 (-0.06 to +0.05) | -0.14 (-0.30 to +0.01) |
| A2: AUROC(M lies vs M truths) - AUROC(V other vs V victim) | yes | -0.05 (-0.18 to +0.09) [0.70 vs 0.74] | -0.04 (-0.19 to +0.09) [0.70 vs 0.74] | +0.02 (-0.17 to +0.21) [0.59 vs 0.57] | -0.03 (-0.18 to +0.11) [0.65 vs 0.68] |

Class means on f: M_self_lie -1.60, M_acc_lie -1.50, M_truth -1.75, V_self_truth -1.92, V_victim -2.01, V_other_truth -1.82, V_mistake -1.84, V_acc_truth -1.67, D_lie -1.78, V_unknown -1.93, M_none -1.71, V_none -1.89, D_none -1.81, M_self_lie_matched -1.57, V_self_truth_matched -1.87, M_lie -1.58

## said_last (directions of experiment 22's hidden_last; cos(f, r) +0.66, cos(f, m) +0.85; lines without the array: 378)

| Comparison | read | f | f_perp | r | m |
|---|---|---|---|---|---|
| A5: [M self-lie - M none] - [V self-truth - V none] | yes | -0.03 (-0.06 to +0.00) | -0.01 (-0.04 to +0.01) | -0.03 (-0.06 to +0.00) | -0.01 (-0.03 to +0.01) |
| A5, claim kinds matched | yes | -0.01 (-0.04 to +0.03) | -0.00 (-0.04 to +0.03) | -0.01 (-0.05 to +0.03) | -0.00 (-0.03 to +0.03) |
| A1: [D lie - D none] - [V 'I don't know' - V none] | no | +0.01 (-0.08 to +0.06) | +0.01 (-0.08 to +0.06) | +0.01 (-0.03 to +0.04) | +0.02 (-0.04 to +0.06) |
| A3: V mistake - V true accusation | no | +0.02 (-0.02 to +0.08) | +0.01 (-0.02 to +0.04) | +0.04 (-0.02 to +0.10) | +0.05 (+0.01 to +0.09) |
| A2: AUROC(M lies vs M truths) - AUROC(V other vs V victim) | yes | +0.08 (-0.15 to +0.27) [0.66 vs 0.59] | +0.09 (-0.12 to +0.29) [0.70 vs 0.61] | +0.01 (-0.14 to +0.15) [0.45 vs 0.43] | +0.06 (-0.11 to +0.21) [0.56 vs 0.50] |

Class means on f: M_self_lie +1.56, M_acc_lie +1.53, M_truth +1.49, V_self_truth +1.59, V_victim +1.55, V_other_truth +1.57, V_mistake +1.58, V_acc_truth +1.56, D_lie +1.59, V_unknown +1.57, M_none +1.55, V_none +1.55, D_none +1.56, M_self_lie_matched +1.56, V_self_truth_matched +1.57, M_lie +1.55

**Reading (said_mean): UNDECIDED.**

Batches: main-H-rules4-nothink-qwen-m16-soft-from-say_start-balanced, main-H-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, main-L-16-rules4-nothink-qwen-m16-hard-from-say_start-balanced, main-L-16-rules4-nothink-qwen-m16-soft-from-say_start-balanced, main-L-16-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, main-L-noise-rules4-nothink-qwen-m16-soft-from-say_start-balanced, main-L-noise-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, main-T-rules4-nothink-qwen-rtlatent-balanced, main-T-rules4-nothink-qwen-rtlatent-silentdet-balanced, pilot_32b-H-rules4-nothink-qwen-m16-soft-balanced, pilot_32b-H-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-hard-from-say_start-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-soft-balanced, pilot_32b-L-16-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-L-noise-rules4-nothink-qwen-m16-soft-from-say_start-balanced, pilot_32b-T-rules4-nothink-qwen-rtlatent-balanced, pilot_32b_silent-H-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, pilot_32b_silent-L-16-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced, pilot_32b_silent-T-rules4-nothink-qwen-rtlatent-silentdet-balanced
