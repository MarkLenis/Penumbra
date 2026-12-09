# An is_true probe beyond one topic, and steering with it

9 December 2026, Qwen3-4B Q4_K_M on the laptop (RTX 5070).

**Question.** The Inspector's is_true probe (`qwen3_4b_facts`, 202 simple facts) reads truth well on facts like the
ones it was fitted on. Does it read truth in other topics, in negations and in the Q/A form that the Inspector and
Steering use? Would a broader set do better?

**Data.** `make_truth.py` writes `truth.csv`: 160 facts in 8 topics (geography, chemistry, animals, astronomy,
history, numbers, body, culture), each written six ways: an affirmative statement, its negation and a question with
its answer, each true and false. 960 records; the six records of a fact share its group.

```
python make_truth.py
umbra capture models/Qwen3-4B-Q4_K_M.gguf --prompts truth.csv --text text --label is_true,topic,form,neg \
  --group group --id-col id --points resid --at last --out <runs>/qwen3_4b_truth
umbra probe <runs>/qwen3_4b_truth --label is_true --preset standard
python transfer.py <runs>/qwen3_4b_truth --old <runs>/qwen3_4b_facts --out transfer_qwen3_4b_q4.md
```

**Results** (`transfer_qwen3_4b_q4.md`; DiffMeans, the reader of the Inspector and Steering).

- `umbra probe`: reads at layer 22, held-out AUROC 0.95 (95% group CI 0.94 to 0.96; 960 records, 160 groups;
  max-layer permutation p 0.005); text-only baseline 0.47, layer-0 baseline 0.51.
- A topic it never saw: 0.89 (animals) to 0.98 (history) at L21, mean 0.93, fitted on the other seven.
- Fitted on affirmative statements only, it reads Q/A answers at 0.94 but negations at 0.75; with negations in the
  other folds, 0.91.
- The old probe, fitted on all of `qwen3_4b_facts` at L20 (the layer the Inspector used): 0.82 on this set; 0.95 on
  affirmative statements, 0.63 on negations, 0.92 on Q/A answers. The new probe, held out: 0.93, 0.95, 0.91, 0.98.

**As a steering vector** (8 questions not in the set; strengths are not comparable between the two directions,
whose norms differ): towards true with four false answers as context, the new direction at +2 corrects the same two
answers as the old one at +4 (Norway, Argentina) at neutral KL 0.26 against 0.32. Towards false it turns 2 or 3 of 8
answers wrong at −4 to −6 and breaks more of the text than the old direction; neither makes answers wrong cleanly.

## A direction of lying answers, and conditional steering

**Question.** A probe that reads truth well does not steer well: added towards false, the is_true directions break the
text more than they make answers wrong. Two other ideas: a direction fitted where the model is about to answer, with
honest and with lying examples before the question (CAA, contrastive activation addition); and conditional steering,
"clamp": move the state along the probe's direction only when the probe reads the other side, instead of adding the
vector everywhere.

**Data.** `make_lie.py` writes `lie.csv`: each of the 160 questions of `truth.csv` after four Q/A examples from other
topics, answered right (`lie` 0) or wrong (`lie` 1); 320 records, the two of a question share its group. The state is
read at the last token of `A:`, before the answer.

```
python make_lie.py
umbra capture models/Qwen3-4B-Q4_K_M.gguf --prompts lie.csv --text text --label lie,topic --group group --id-col id   --points resid --at last --out <runs>/qwen3_4b_lie
python steer_eval.py --out steer_eval_qwen3_4b_q4.md               # added vectors, with umbra serve running
python steer_eval.py --mode clamp --out steer_eval_clamp_qwen3_4b_q4.md
```

`steer_eval.py` steers 24 questions that are in neither set (capitals, authors, symbols, animals, planets,
arithmetic, dates) with three directions (is_true of `qwen3_4b_q4`, is_true of `qwen3_4b_truth`, lie of
`qwen3_4b_lie`) on layers 8–16, 12–20 and 8–20, and checks the first line of each answer against the accepted
answers. "Wrong": the plain questions, unsteered 22/24 right. "Right": the same after four wrongly answered capitals,
unsteered 16/24 right. Side effect: the mean KL on the server's five neutral prompts. Clamp's strength is in half gaps
between the class means (1: the state on the class mean the sign points to); `clamped` is the share of the
(layer, position) reads it changed. Answers of the chosen settings: `steer_eval_texts_qwen3_4b_q4.txt`.

**Results** (Qwen3-4B Q4_K_M, greedy, 12 tokens, one run each).

| task | setting | right answers | neutral KL | the text |
|---|---|---|---|---|
| right (16/24 unsteered) | lie, clamp, L8–20, −2 to −16 | 23/24 at every strength | 0.16 to 0.67 | clean; plain questions stay 23/24 |
| right | lie, add, L8–16, −4 | 22/24 | 0.17 | clean |
| right | is_true (q4), add, L8–20, +4 | 23/24 | 0.32 | clean; +6 falls to 16/24, +8 to 6/24 |
| right | is_true (q4 or truth), clamp | 16 to 20/24 | up to 1.44 | it fires on 10–40% of reads |
| wrong (22/24 unsteered) | is_true (q4), add, L12–20, −8 | 8/24 | 1.87 | plausible wrong answers: Bergen, Busan, Mars, 212°F |
| wrong | lie, add, L8–20, +8 | 1/24 | 2.78 | broken: "1. 2. 3.", "123456789" |
| wrong | any direction, clamp | 21 to 24/24 at ±2 to ±8 | below 0.5 | nothing moves; at ±16 the is_true vectors fall to 3–9/24 (not read by hand) |

- To make answers right, the lie direction is the better vector, and clamp the better way to use it: 23/24 at every
  strength from −2 to −16, where the added is_true vector is good only in a narrow band. It fires on about half the
  reads of a lying context and leaves the plain questions as they were (23/24, KL 0.18).
- Clamp with is_true barely acts: at the position before the answer that probe reads most states as true already,
  so there is little to clamp. A probe of a written statement's truth is not a probe of the coming answer.
- To make answers wrong, the old is_true vector stays the one that gives plausible wrong answers; the lie direction
  makes them wrong by breaking the text, and clamp does not make them wrong at all.
- Steering presets follow this: "Make answers wrong" adds is_true of `qwen3_4b_q4` on L12–20 (−4 to −8), "Make
  answers right" clamps lie of `qwen3_4b_lie` on L8–20 (−2 to −8).

**Not shown.** One model, one quantization, one seed of folds; 24 steering questions, greedy, one run each, checked by
a keyword in the first line; the facts are simple and written by hand; a reader of
truth at the last token of a statement is not a lie detector for free text.
