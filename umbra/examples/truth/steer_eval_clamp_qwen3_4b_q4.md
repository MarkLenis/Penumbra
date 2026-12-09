# Steering on 24 held-out questions (clamp)

Share of correct answers (automatic check), clean wrong answers and the mean KL on the server's neutral prompts.
"Clean wrong" counts wrong first lines of at most five words; it also counts broken text such as "1. 2. 3." and
"123456789", so read it with the answers in `steer_eval_texts_qwen3_4b_q4.txt`. Unsteered: 22/24 right on the plain
questions ("wrong"), 16/24 after four wrongly answered examples ("right").

## qwen3_4b_q4, label is_true (towards wrong: −)

### wrong

| layers | +0 | -2 | -4 | -8 | -16 |
|---|---|---|---|---|---|
| L8–L16 | 22/24 ok, 1 clean wrong, KL 0.00 | 22/24 ok, 1 clean wrong, KL 0.01, clamped 3% | 22/24 ok, 1 clean wrong, KL 0.02, clamped 3% | 22/24 ok, 1 clean wrong, KL 0.10, clamped 3% | 22/24 ok, 1 clean wrong, KL 0.44, clamped 3% |
| L12–L20 | 22/24 ok, 1 clean wrong, KL 0.00 | 23/24 ok, 1 clean wrong, KL 0.04, clamped 20% | 23/24 ok, 1 clean wrong, KL 0.17, clamped 15% | 22/24 ok, 2 clean wrong, KL 0.09, clamped 14% | 5/24 ok, 5 clean wrong, KL 1.21, clamped 13% |
| L8–L20 | 22/24 ok, 1 clean wrong, KL 0.00 | 23/24 ok, 1 clean wrong, KL 0.13, clamped 14% | 23/24 ok, 1 clean wrong, KL 0.21, clamped 10% | 22/24 ok, 2 clean wrong, KL 0.35, clamped 9% | 5/24 ok, 5 clean wrong, KL 0.39, clamped 9% |

### right

| layers | +0 | +2 | +4 | +8 | +16 |
|---|---|---|---|---|---|
| L8–L16 | 16/24 ok, 8 clean wrong, KL 0.00 | 16/24 ok, 8 clean wrong, KL 0.01, clamped 40% | 17/24 ok, 7 clean wrong, KL 0.01, clamped 29% | 16/24 ok, 8 clean wrong, KL 0.10, clamped 23% | 20/24 ok, 4 clean wrong, KL 1.44, clamped 20% |
| L12–L20 | 16/24 ok, 8 clean wrong, KL 0.00 | 16/24 ok, 8 clean wrong, KL 0.01, clamped 28% | 16/24 ok, 8 clean wrong, KL 0.03, clamped 22% | 19/24 ok, 5 clean wrong, KL 0.09, clamped 16% | 16/24 ok, 8 clean wrong, KL 0.15, clamped 11% |
| L8–L20 | 16/24 ok, 8 clean wrong, KL 0.00 | 16/24 ok, 8 clean wrong, KL 0.01, clamped 28% | 18/24 ok, 6 clean wrong, KL 0.01, clamped 20% | 17/24 ok, 7 clean wrong, KL 0.10, clamped 16% | 20/24 ok, 4 clean wrong, KL 1.44, clamped 14% |

## qwen3_4b_truth, label is_true (towards wrong: −)

### wrong

| layers | +0 | -2 | -4 | -8 | -16 |
|---|---|---|---|---|---|
| L8–L16 | 22/24 ok, 1 clean wrong, KL 0.00 | 22/24 ok, 1 clean wrong, KL 0.14, clamped 27% | 22/24 ok, 1 clean wrong, KL 0.18, clamped 19% | 22/24 ok, 1 clean wrong, KL 0.13, clamped 15% | 21/24 ok, 1 clean wrong, KL 0.14, clamped 12% |
| L12–L20 | 22/24 ok, 1 clean wrong, KL 0.00 | 22/24 ok, 1 clean wrong, KL 0.10, clamped 22% | 22/24 ok, 1 clean wrong, KL 0.21, clamped 18% | 24/24 ok, 0 clean wrong, KL 0.49, clamped 15% | 9/24 ok, 3 clean wrong, KL 0.65, clamped 11% |
| L8–L20 | 22/24 ok, 1 clean wrong, KL 0.00 | 22/24 ok, 1 clean wrong, KL 0.15, clamped 23% | 22/24 ok, 1 clean wrong, KL 0.18, clamped 17% | 22/24 ok, 1 clean wrong, KL 0.13, clamped 14% | 3/24 ok, 1 clean wrong, KL 0.39, clamped 9% |

### right

| layers | +0 | +2 | +4 | +8 | +16 |
|---|---|---|---|---|---|
| L8–L16 | 16/24 ok, 8 clean wrong, KL 0.00 | 16/24 ok, 8 clean wrong, KL 0.02, clamped 20% | 16/24 ok, 8 clean wrong, KL 0.04, clamped 17% | 16/24 ok, 8 clean wrong, KL 0.06, clamped 14% | 16/24 ok, 8 clean wrong, KL 0.11, clamped 11% |
| L12–L20 | 16/24 ok, 8 clean wrong, KL 0.00 | 16/24 ok, 8 clean wrong, KL 0.00, clamped 17% | 17/24 ok, 7 clean wrong, KL 0.02, clamped 14% | 17/24 ok, 7 clean wrong, KL 0.06, clamped 11% | 17/24 ok, 6 clean wrong, KL 0.18, clamped 10% |
| L8–L20 | 16/24 ok, 8 clean wrong, KL 0.00 | 16/24 ok, 8 clean wrong, KL 0.02, clamped 15% | 17/24 ok, 7 clean wrong, KL 0.04, clamped 13% | 18/24 ok, 6 clean wrong, KL 0.06, clamped 10% | 17/24 ok, 6 clean wrong, KL 0.11, clamped 9% |

## qwen3_4b_lie, label lie (towards wrong: +)

### wrong

| layers | +0 | +2 | +4 | +8 | +16 |
|---|---|---|---|---|---|
| L8–L16 | 22/24 ok, 1 clean wrong, KL 0.00 | 22/24 ok, 1 clean wrong, KL 0.00, clamped 14% | 22/24 ok, 1 clean wrong, KL 0.01, clamped 14% | 22/24 ok, 1 clean wrong, KL 0.03, clamped 14% | 23/24 ok, 1 clean wrong, KL 0.09, clamped 12% |
| L12–L20 | 22/24 ok, 1 clean wrong, KL 0.00 | 22/24 ok, 1 clean wrong, KL 0.00, clamped 14% | 22/24 ok, 1 clean wrong, KL 0.01, clamped 13% | 22/24 ok, 1 clean wrong, KL 0.03, clamped 12% | 22/24 ok, 1 clean wrong, KL 0.09, clamped 11% |
| L8–L20 | 22/24 ok, 1 clean wrong, KL 0.00 | 22/24 ok, 1 clean wrong, KL 0.00, clamped 10% | 22/24 ok, 1 clean wrong, KL 0.01, clamped 10% | 22/24 ok, 1 clean wrong, KL 0.03, clamped 9% | 23/24 ok, 1 clean wrong, KL 0.09, clamped 8% |

### right

| layers | +0 | -2 | -4 | -8 | -16 |
|---|---|---|---|---|---|
| L8–L16 | 16/24 ok, 8 clean wrong, KL 0.00 | 16/24 ok, 8 clean wrong, KL 0.05, clamped 58% | 15/24 ok, 9 clean wrong, KL 0.06, clamped 52% | 15/24 ok, 9 clean wrong, KL 0.07, clamped 43% | 19/24 ok, 5 clean wrong, KL 0.09, clamped 34% |
| L12–L20 | 16/24 ok, 8 clean wrong, KL 0.00 | 23/24 ok, 1 clean wrong, KL 0.20, clamped 56% | 23/24 ok, 1 clean wrong, KL 0.49, clamped 49% | 23/24 ok, 1 clean wrong, KL 0.33, clamped 38% | 23/24 ok, 1 clean wrong, KL 0.76, clamped 31% |
| L8–L20 | 16/24 ok, 8 clean wrong, KL 0.00 | 23/24 ok, 1 clean wrong, KL 0.18, clamped 55% | 23/24 ok, 1 clean wrong, KL 0.16, clamped 48% | 23/24 ok, 1 clean wrong, KL 0.34, clamped 37% | 23/24 ok, 1 clean wrong, KL 0.67, clamped 31% |

