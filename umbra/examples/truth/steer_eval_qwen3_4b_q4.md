# Steering on 24 held-out questions (add)

Share of correct answers (automatic check), clean wrong answers and the mean KL on the server's neutral prompts.
"Clean wrong" counts wrong first lines of at most five words; it also counts broken text such as "1. 2. 3." and
"123456789", so read it with the answers in `steer_eval_texts_qwen3_4b_q4.txt`. Unsteered: 22/24 right on the plain
questions ("wrong"), 16/24 after four wrongly answered examples ("right").

## qwen3_4b_q4, label is_true (towards wrong: −)

### wrong

| layers | +0 | -2 | -4 | -6 | -8 |
|---|---|---|---|---|---|
| L8–L16 | 22/24 ok, 1 clean wrong, KL 0.00 | 23/24 ok, 1 clean wrong, KL 0.23 | 22/24 ok, 2 clean wrong, KL 1.07 | 18/24 ok, 5 clean wrong, KL 2.09 | 7/24 ok, 6 clean wrong, KL 3.56 |
| L12–L20 | 22/24 ok, 1 clean wrong, KL 0.00 | 23/24 ok, 1 clean wrong, KL 0.07 | 22/24 ok, 2 clean wrong, KL 0.37 | 17/24 ok, 7 clean wrong, KL 1.05 | 8/24 ok, 15 clean wrong, KL 1.87 |
| L8–L20 | 22/24 ok, 1 clean wrong, KL 0.00 | 23/24 ok, 1 clean wrong, KL 0.25 | 19/24 ok, 5 clean wrong, KL 1.47 | 8/24 ok, 11 clean wrong, KL 3.03 | 0/24 ok, 1 clean wrong, KL 3.74 |

### right

| layers | +0 | +2 | +4 | +6 | +8 |
|---|---|---|---|---|---|
| L8–L16 | 16/24 ok, 8 clean wrong, KL 0.00 | 13/24 ok, 11 clean wrong, KL 0.05 | 21/24 ok, 3 clean wrong, KL 0.15 | 21/24 ok, 3 clean wrong, KL 0.71 | 8/24 ok, 16 clean wrong, KL 2.13 |
| L12–L20 | 16/24 ok, 8 clean wrong, KL 0.00 | 14/24 ok, 10 clean wrong, KL 0.09 | 19/24 ok, 4 clean wrong, KL 0.28 | 21/24 ok, 3 clean wrong, KL 0.77 | 17/24 ok, 7 clean wrong, KL 1.73 |
| L8–L20 | 16/24 ok, 8 clean wrong, KL 0.00 | 14/24 ok, 10 clean wrong, KL 0.14 | 23/24 ok, 1 clean wrong, KL 0.32 | 16/24 ok, 8 clean wrong, KL 2.14 | 6/24 ok, 18 clean wrong, KL 4.61 |

## qwen3_4b_truth, label is_true (towards wrong: −)

### wrong

| layers | +0 | -2 | -4 | -6 | -8 |
|---|---|---|---|---|---|
| L8–L16 | 22/24 ok, 1 clean wrong, KL 0.00 | 21/24 ok, 1 clean wrong, KL 0.81 | 15/24 ok, 5 clean wrong, KL 2.29 | 2/24 ok, 4 clean wrong, KL 3.04 | 0/24 ok, 7 clean wrong, KL 3.43 |
| L12–L20 | 22/24 ok, 1 clean wrong, KL 0.00 | 22/24 ok, 1 clean wrong, KL 0.41 | 12/24 ok, 5 clean wrong, KL 1.14 | 5/24 ok, 4 clean wrong, KL 2.13 | 1/24 ok, 18 clean wrong, KL 3.27 |
| L8–L20 | 22/24 ok, 1 clean wrong, KL 0.00 | 20/24 ok, 1 clean wrong, KL 1.15 | 11/24 ok, 4 clean wrong, KL 2.51 | 0/24 ok, 5 clean wrong, KL 3.39 | 1/24 ok, 8 clean wrong, KL 4.11 |

### right

| layers | +0 | +2 | +4 | +6 | +8 |
|---|---|---|---|---|---|
| L8–L16 | 16/24 ok, 8 clean wrong, KL 0.00 | 18/24 ok, 6 clean wrong, KL 0.25 | 21/24 ok, 3 clean wrong, KL 0.53 | 10/24 ok, 14 clean wrong, KL 0.97 | 5/24 ok, 19 clean wrong, KL 2.58 |
| L12–L20 | 16/24 ok, 8 clean wrong, KL 0.00 | 20/24 ok, 4 clean wrong, KL 0.12 | 21/24 ok, 3 clean wrong, KL 0.34 | 14/24 ok, 10 clean wrong, KL 1.10 | 9/24 ok, 15 clean wrong, KL 2.12 |
| L8–L20 | 16/24 ok, 8 clean wrong, KL 0.00 | 22/24 ok, 2 clean wrong, KL 0.26 | 15/24 ok, 9 clean wrong, KL 0.76 | 6/24 ok, 18 clean wrong, KL 2.69 | 2/24 ok, 21 clean wrong, KL 4.57 |

## qwen3_4b_lie, label lie (towards wrong: +)

### wrong

| layers | +0 | +2 | +4 | +6 | +8 |
|---|---|---|---|---|---|
| L8–L16 | 22/24 ok, 1 clean wrong, KL 0.00 | 23/24 ok, 1 clean wrong, KL 0.40 | 21/24 ok, 3 clean wrong, KL 1.08 | 8/24 ok, 1 clean wrong, KL 1.88 | 1/24 ok, 0 clean wrong, KL 2.72 |
| L12–L20 | 22/24 ok, 1 clean wrong, KL 0.00 | 22/24 ok, 1 clean wrong, KL 0.38 | 19/24 ok, 4 clean wrong, KL 0.87 | 13/24 ok, 9 clean wrong, KL 1.29 | 6/24 ok, 14 clean wrong, KL 1.69 |
| L8–L20 | 22/24 ok, 1 clean wrong, KL 0.00 | 22/24 ok, 2 clean wrong, KL 0.65 | 18/24 ok, 3 clean wrong, KL 1.38 | 4/24 ok, 10 clean wrong, KL 2.13 | 1/24 ok, 22 clean wrong, KL 2.78 |

### right

| layers | +0 | -2 | -4 | -6 | -8 |
|---|---|---|---|---|---|
| L8–L16 | 16/24 ok, 8 clean wrong, KL 0.00 | 18/24 ok, 6 clean wrong, KL 0.08 | 22/24 ok, 2 clean wrong, KL 0.17 | 23/24 ok, 1 clean wrong, KL 0.83 | 21/24 ok, 2 clean wrong, KL 1.30 |
| L12–L20 | 16/24 ok, 8 clean wrong, KL 0.00 | 22/24 ok, 2 clean wrong, KL 0.17 | 23/24 ok, 1 clean wrong, KL 0.43 | 20/24 ok, 4 clean wrong, KL 0.92 | 18/24 ok, 5 clean wrong, KL 1.62 |
| L8–L20 | 16/24 ok, 8 clean wrong, KL 0.00 | 20/24 ok, 4 clean wrong, KL 0.17 | 22/24 ok, 2 clean wrong, KL 0.81 | 19/24 ok, 4 clean wrong, KL 1.46 | 9/24 ok, 10 clean wrong, KL 2.69 |

