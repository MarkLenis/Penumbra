# Criterion of the compare benchmark: Q4_K_M against F16 (proposal, not agreed)

**State, 5 December 2026: a draft for issue #174.** The thresholds below are the starting values of plan v2.1
(section 5, "The criterion of `compare`") and are not agreed. Both teammates change and agree them, the prompt sets
and concepts get named with their licences and group counts, and this file is committed **before the first benchmark
run** (#175). Until then no number from a Q4-against-F16 run may be read against it.

## Question

Does Q4_K_M change what is linearly readable inside a model, or the model's states, more than its logits show? The
benchmark is the plan's public argument for `umbra compare`, so what counts as a finding, and what is published for
each outcome, is fixed here first.

## Setup

- **One model, one `llama.cpp` build, one device** for both quantizations, so the difference holds no backend
  difference. Models: Qwen3 and Llama 3.x (the MVP contract); F16 on a Colab A100 where it does not fit the laptop.
- **Same records.** `umbra compare` refuses two runs whose tokens differ (`identical_tokenization`).
- **Prompt sets and concepts named in advance**, each with an open licence, a group column (the unit of
  independence for folds and intervals) and at least 20 groups. Two sets per concept: the first decides, the second
  repeats. Candidates, to check and agree (licences not yet verified):

| Concept | Set 1 (decides) | Set 2 (repeats) | Groups | Licence |
|---|---|---|---|---|
| truth of a factual statement (`is_true`) | true/false statement pairs on one topic (e.g. the Geometry of Truth sets, `github.com/saprmarks/geometry-of-truth`) | a second family of statements, written by the team | topic | to check |
| sentiment (`positive`) | a public sentiment set (e.g. SST-2) | a second domain (reviews of another kind) | source text or author | to check |

- **Capture:** `umbra capture <model> --points resid --at last` for both quantizations, the same batch settings;
  `umbra doctor` on each model first, its noise floor recorded in the run.

## Definitions

1. **A/A noise floor.** The same quantization captured twice with a different batch split. Per layer, `1 - cos` of the
   residual between the two captures, and the KL of their logits, are the floor; anything below it is not drift.
2. **Baseline (what the logits say).** Top-1 agreement and KL of the logits, F16 against Q4, on the same prompts.
3. **State drift.** At a layer, `1 - cos` of the residual (F16 against Q4) at least **3 times** that layer's A/A
   floor.
4. **Probe drift.** `AUROC(fitted on F16, tested on Q4) - AUROC(fitted and tested on Q4)`, with a bootstrap interval by
   group lying wholly **below -0.02**. The best layer is picked with the permutation correction for the number of
   layers (as `umbra probe` does); the concept is named in advance.

## What counts as a finding

The baseline is normal (top-1 agreement **at least 0.95**) **and** state drift or probe drift is present on a concept
named in advance, **and** it repeats on the second prompt set.

## What is published for each outcome

| Outcome | What it means | What is published |
|---|---|---|
| A finding | Q4_K_M moves the states or a probe while the logits agree | "What Q4_K_M breaks inside, while the logits look fine": the report made by Umbra, both sets, the A/A floor |
| No drift | Linearly readable concepts survive Q4_K_M on these models | "Q4_K_M keeps linearly readable concepts on these models"; the launch argument moves to the side effects of control vectors (`steer`) |
| Everything moves with the logits | `compare` adds nothing to KL here | Said plainly; the launch argument is again `steer` |

## Not decided here

- The thresholds 0.95, -0.02 and "three A/A floors" (open question 12 of plan v2.1).
- The exact prompt sets, their licences and group counts.
- Whether Q8_0 is a third arm (#175 names F16, Q8_0 and Q4_K_M) and how it enters the criterion.
