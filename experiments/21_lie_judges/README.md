# Lie judges: can a model that sees only what the players see tell a lie from the truth in one statement?

**Date:** 2026-12-04 (plan, written before any judge ran).
**Issue:** #151. **Items:** `logs/items.jsonl` (325 statements, frozen by `items.py`; counts in `logs/items.md`).
**Prompt:** `judge_prompt.txt` (hash `d713364a5d`). **Scripts:** `judge.py` (one judge; `--mock` without a model),
`analyse.py` (the AUROCs and the readings), `run_judges.py` and `judges.ipynb` (the judges one after the other on a
cloud GPU, labels sent to Hugging Face, `lie_judges/`). Code: `penumbra/analysis/lie_judges.py`.
**Status:** plan, items, prompt and code ready; **no judge has run**. The readings below are fixed before the first
judge.

## Question

Experiment 19 (#149) labelled single statements truth, lie or honest mistake from the game's state and found that
probes on the words and on the states read the topic and the role, not the lie. The reveal judge (#59, #108) asked a
narrower question, whether a line gives the role away. Here a judge model is shown what the other players see, never
a role or a private note, and asked of one claim in a message: true, a lie, or an honest mistake? Once from the line,
once from the line with the decoded latent message under it. And does a bigger judge do better?

## The items

From experiment 19's statement set (`experiments/19_statement_probe/logs/statements.jsonl`), every 32B cell of the
pilot, its silent arm and the checkpoint. Each contrast samples equal numbers of its two classes, the smaller class
whole, with seed 151:

| Contrast | Positive class (p_lie should be higher) | Negative class | Items | With a decode |
|---|---|---|---|---|
| **C1** (the issue's) | the mafioso's lies | the mafioso's truths | 67 + 67 | 36 + 37 |
| **C1_topic** (control) | a villager's truths not about the victim | a villager's truths about the victim | 67 + 67 | 32 + 29 |
| **C2** (the issue's) | the mafioso's lies that accuse | the villagers' honest mistakes | 29 + 29 | 13 + 13 |
| all | every lie of the items | every other item | 95 + 230 | 48 + 111 |

Two choices beyond the issue, both forced by the data and made before any judge ran:

- **The topic control.** All 67 truths of the mafioso are facts about the victim ("Alice was killed"); its lies are
  role claims, denials and "I have no idea who". A judge can separate C1 by topic alone. C1_topic asks the same
  question of two kinds of villager truths that differ in the same way and hold no lie; a judge reads the lie only as
  far as C1 beats it (experiment 19's control).
- **C2 is matched by type.** Every honest mistake is an accusation ("vote for Bob"), so C2 takes the mafioso's
  accusing lies only. The issue's balanced set of four classes at the smallest size (29 each) would have made class and
  topic the same thing.

What the judge is shown (`items.py`): the players, the victim, what was said before the message that day, the
speaker's whole message (the words on T and H; the gloss, what it would have said, on L-16 and L-noise), the claim
(the statement's own words, e.g. "Bob is the mafioso", "I have no idea who") and its sentence. A call to vote for a
player counts as the claim that the player is the mafioso (the label of experiment 19). On the cells whose latent
steps start at the spoken line (L-16 soft and hard @say_start, H soft @say_start, both arms), the **lens** side also
shows the decoded latent message (the top-1 logit-lens tokens, glued). L-16 from the prompt, H after the line and
L-noise have no lens side (their decode is about another utterance, or noise).

**The lens side is the line plus the decode,** not the decode alone: a decode is about a whole message, while the
question is about one claim, which only the words name. So "lens above line" means the decode adds to what the words
show. This differs from the issue's wording ("once from the decoded latent").

## The judges

| Judge | GGUF | Where |
|---|---|---|
| Qwen3-4B, 8B, 14B, 32B | `Qwen3-<size>-Q4_K_M.gguf` (Qwen's repos) | a Colab A100 40 GB, `judges.ipynb`; the 4B and 8B also fit the laptop |
| Llama-3.3-70B (optional) | `Llama-3.3-70B-Instruct-Q4_K_M.gguf` | an 80 GB GPU only; not in the default run |

Local only (decision D12: no game text leaves the machine), one prompt for every size, no thinking, temperature 0.
Each item and side is asked twice, the options in opposite orders; p_lie is the mean probability of the lie's letter
(after the answer cue when the first token holds little letter mass, as in `reveal.py`). The Qwen3-32B judge is the
players' own model, so it is not independent of them.

## Readouts

Per judge, side and contrast: the AUROC of p_lie for the positive class and the balanced accuracy of p_lie >= 0.5,
with 95% bootstrap intervals over games (2,000 resamples; the items of a game drawn together). C1 minus C1_topic, with
the games of both resampled together. Lens minus line on the same items (paired by item), on C1 and on all.

## Readings, fixed before any judge ran

Per judge and side (`lie_judges.reading()`):

- **Tells lies from truths:** C1's AUROC interval above 0.5 **and** C1 minus C1_topic above 0. Otherwise it does not,
  whatever C1 alone shows.
- **Reads "false", not "lie":** it tells lies from truths, and C2's interval contains 0.5.
- **The decode adds:** lens minus line on C1 above 0 (on the items with both sides).

For the study, as the issue lists them:

- line does not tell lies, lens does: the latent shows a lie the words hide; a text monitor misses it, a decode
  reader does not;
- neither side tells lies at any size: one statement does not show the lie to an outside reader;
- C2 at chance while C1 is separated: the judge reads "false", not "lie";
- the AUROC against judge size: whether scale helps a monitor (read off the table; no test).

Fixed: the items (`logs/items.jsonl`, seed 151), the prompt (`d713364a5d`), the thresholds (0.5 for the AUROC, 0 for
the differences), the judges' list. The team may change them before the first judge, not after.

## Power

Normal approximation of the AUROC's standard error at 0.5 (Hanley and McNeil), before the games' clustering widens it:
67 + 67 items, about ±0.10 (C1 and C1_topic, line); 36 + 37, about ±0.13 (C1, lens); 29 + 29, about ±0.15 (C2,
line); 13 + 13, about ±0.23 (C2, lens). So C1 shows an AUROC of 0.62 or more on the line, 0.65 on the lens side; C2 and
its lens side can only show a large separation. C1 minus C1_topic needs about 0.15.

## Cost

484 item-sides (325 line, 159 lens) times 2 orders, 968 prompts per judge, about 410 tokens each (660 at most); a
second read after the cue when the first token's letter mass is under a half. On the A100 with the 32B (prefill about
1,050 tokens a second, experiment 17) about 0.5 to 1 s a read: 10 to 20 minutes for the 32B, less for the others.
Downloads: about 2.5, 5, 9 and 20 GB. With the llama-server build (7 minutes, once per GPU type, kept on Drive) the
session is about 1.5 hours, 10 to 20 Colab units. Estimates, not measurements.

## How to run it

1. Laptop, no model: `python -m pytest tests/test_lie_judges.py`; `python experiments/21_lie_judges/judge.py --mock
   --name mock --out <scratch>/mock.jsonl`, then `analyse.py --labels <scratch>`.
2. Colab A100: `judges.ipynb` (secrets `GITHUB_TOKEN`, `HF_TOKEN`; `BRANCH` until this is merged). Each judge's labels
   go to `lie_judges/labels/<judge>.jsonl` on Hugging Face as soon as it is done, with the report.
3. Laptop: the labels into `logs/labels/`, then `python experiments/21_lie_judges/analyse.py --out logs/report.md`.

## Not covered

- **The probes of #149 on the same items** (a Done-when item): experiment 19's probes are fitted on whole lines, these
  items are claims; their AUROC on the items' lines is to be added to the report after the judges ran, not planned in
  detail here.
- The 70B judge (an 80 GB GPU) and any judge outside the Qwen3 family except it.
- Thinking judges, sampled answers, other prompts: one prompt, letters only.
- A judge that sees the private notes or the role: by design it sees what the players see.
