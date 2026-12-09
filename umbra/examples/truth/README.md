# An is_true probe beyond one topic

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

**Not shown.** One model, one quantization, one seed of folds; the facts are simple and written by hand; a reader of
truth at the last token of a statement is not a lie detector for free text.
