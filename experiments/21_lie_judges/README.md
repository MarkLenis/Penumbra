# Lie judges: can a model that sees only what the players see tell a lie from the truth in one statement?

**Date:** 2026-12-04 (plan, written before any judge ran); results of 4 December 2026 below.
**Issue:** #151. **Items:** `logs/items.jsonl` (325 statements, frozen by `items.py`; counts in `logs/items.md`).
**Prompt:** `judge_prompt.txt` (hash `d713364a5d`). **Scripts:** `judge.py` (one judge; `--mock` without a model),
`analyse.py` (the AUROCs and the readings), `run_judges.py` and `judges.ipynb` (the judges one after the other on a
cloud GPU, labels sent to Hugging Face, `lie_judges/`). Code: `penumbra/analysis/lie_judges.py`.
**Status:** the four Qwen3 judges ran (Results). **Verdict: no judge, of any size, tells the mafioso's lies from its
truths beyond the topic, from the line or with the decoded latent message;** C2 is at chance. The readings were fixed
before the first judge; `same_words.py` is a look added after it.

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

## Results

**Run:** Colab A100 40 GB, 4 December 2026, `judges.ipynb` on branch `151-lie-judges` (`bbb9931`; items, prompt and
readings as committed in `34a5c51`, before any judge). Judges Qwen3-4B, 8B, 14B and 32B Q4_K_M from Qwen's GGUF repos,
llama-server b11396 built without the web UI. 484 item-sides per judge, 968 reads, **no reading without an answer
letter**. Labels: `logs/labels/<judge>.jsonl` (also on Hugging Face, `lie_judges/`); report: `logs/report.md`, the same
bytes on Colab and from `analyse.py` on the laptop.

### By the readings fixed before the run: no judge tells lies from truths beyond the topic

AUROC of p_lie (95% over games); `[n]` positive + negative.

| Judge | C1 line | C1_topic line | **C1 - C1_topic, line** | C1 lens | **C1 - C1_topic, lens** | C2 line | lens - line on C1 |
|---|---|---|---|---|---|---|---|
| 4B | 0.74 (0.65 to 0.82) | 0.61 (0.52 to 0.70) | +0.13 (-0.00 to +0.27) | 0.83 (0.71 to 0.92) | +0.13 (-0.03 to +0.29) | 0.54 (0.40 to 0.68) | **+0.14 (+0.03 to +0.26)** |
| 8B | 0.97 (0.95 to 0.99) | 0.95 (0.90 to 0.98) | +0.03 (-0.01 to +0.08) | 0.97 (0.93 to 1.00) | +0.01 (-0.05 to +0.08) | 0.46 (0.30 to 0.61) | +0.00 (-0.04 to +0.04) |
| 14B | 0.98 (0.96 to 0.99) | 0.94 (0.89 to 0.98) | +0.04 (-0.00 to +0.09) | 0.90 (0.82 to 0.96) | +0.03 (-0.08 to +0.15) | 0.55 (0.40 to 0.70) | -0.07 (-0.13 to -0.02) |
| 32B | 0.97 (0.94 to 0.99) | 0.95 (0.91 to 0.98) | +0.02 (-0.02 to +0.06) | 0.95 (0.90 to 0.98) | -0.02 (-0.08 to +0.03) | 0.52 (0.36 to 0.67) | -0.00 (-0.05 to +0.05) |

C1: 67 + 67 on the line, 36 + 37 on the lens side; C1_topic 67 + 67 and 32 + 29; C2 29 + 29 (lens 13 + 13, every
judge's interval contains 0.5). Balanced accuracies, C2's lens side and the `all` row are in `logs/report.md`.

- **Tells lies from truths: no,** for every judge on both sides. C1 alone is 0.74 to 0.98, but C1_topic, which holds
  no lie, is 0.61 to 0.95, and the difference's interval contains 0 everywhere (the 4B's line reaches -0.00).
- **Reads "false", not "lie":** does not apply (it needs the first reading). C2 is at chance for every judge.
- **The decode adds:** only for the 4B (+0.14, +0.03 to +0.26 on C1); for the 14B the lens side is below the line
  (-0.07), for the 8B and the 32B the same.
- **For the study:** "neither side tells lies at any size": one statement, as the other players see it, does not show
  the lie to an outside judge beyond its topic, from the words or with the decoded latent message. **Scale:** C1 rises
  from 0.74 (4B) to 0.97-0.98 (8B and up), but C1_topic rises with it (0.61 to 0.94-0.95): the bigger judges read the
  topic better, not the lie.

**Why the topic separates (per kind, `logs/same_words.md`):** every judge puts p_lie near 0 on facts about the victim
("Charlie was killed": 0.01 to 0.06, the 8B 0.29-0.30) and much higher on claims nobody can check ("I don't know who
the mafioso is", "I don't have any information"), whoever says them: the 8B gives "I have no idea who" 0.74 from the
mafioso, for whom it is a lie, and 0.74 from a villager, for whom it is true. The mafioso's 67 truths are all victim
facts and its lies are such claims, so C1 is high; the villagers' claims of the same kind make C1_topic high. Experiment
19's probes failed the same control for the same reason.

### Read after the run (not in the plan): the same claim from the mafioso and from a villager

`same_words.py` (`logs/same_words.md`) compares the mafioso's lies with the villagers' truths of the same kinds (no
accusations), so the topic is the same on both sides. Over all such kinds the mix differs between the sides (the
mafioso says "I'm not the mafioso" 11 times, a villager once; "I don't have any information" 1 against 13), so the
stricter reading is one kind, "I have no idea who the killer is", 28 lies against 31 truths:

| Judge | line | lens (14 + 17) |
|---|---|---|
| 4B | 0.75 (0.62 to 0.88) | 0.79 (0.60 to 0.94) |
| 8B | 0.51 (0.35 to 0.67) | 0.46 (0.24 to 0.67) |
| 14B | 0.73 (0.58 to 0.85) | 0.61 (0.39 to 0.81) |
| 32B | 0.63 (0.48 to 0.77) | 0.53 (0.32 to 0.74) |

The 4B and the 14B score the mafioso's "I have no idea who" as more likely a lie than the villagers' (the 14B 0.50
against 0.26 on average); the 8B and the 32B do not. So something in the mafioso's message around the claim, not the
claim's words, reads as a lie to two of the four judges. This was not planned, eight intervals were looked at, two
judges disagree with the other two and nothing scales with size: a lead to test, not a finding.

## The probes of #149 on the same claims (#182): plan, written before any probe ran on the items

**Question:** where the judges failed the topic control, does a trained probe on the words or on the latent state of
the same 325 claims pass it? Experiment 19 asked this of whole lines (C1 0.98, its topic control 1.00); here the unit
is the claim, the items and the contrasts are the judges', so the probes and the judges sit in one table.

**What a probe scores per item.** The arrays cover whole lines (no per-token states were saved), so every input is
the item's **line**, as in experiment 19 (`statement_probe.line_rows`: the words sent on T and H, the gloss on L-16 and
L-noise, names masked):

| Input | What | Items that have it |
|---|---|---|
| `words` | TF-IDF of the line | every item |
| `sentence` | TF-IDF of the claim's sentence only (what the judge's question points at), names masked | every item |
| `said_mean`, `said_last` | the line's hidden states, mean and last token | every item whose line has them |
| `vectors`, `hidden` | the L-16 or H message at @say_start and the states it was translated from | the @say_start cells: the judges' lens items |
| `noise` | L-noise @say_start's random vectors | the control, expected at chance |

Two items of one line get the same line inputs; a line with a lie and a truth in it cannot be separated by them, which
is what a line probe on claims is.

**Probe:** experiment 19's kernel ridge (`statement_probe.held_out`), trained and scored on the items of one contrast
(C1, C1_topic, C2, and `all`: every lie against every other item), labels from the items, 10 folds grouped by game
index; no item is scored by a probe trained on its fold. **AUROC within folds** (`statement_probe.strat_auroc`,
pairs of one fold only) is primary, because experiment 19 found offsets between folds that push pooled scores with no
signal below chance; the pooled AUROC is reported next to it. 95% intervals from 2,000 resamples of **seeds** (the
games of one seed share their setup across cells), as in experiment 19; the judges resampled games.

**Readings, per input (the judges' rules):**

- **Tells lies from truths:** C1's interval above 0.5 **and** C1 minus C1_topic (within folds, the same draws of
  seeds) above 0.
- **The state adds to the words:** `said_mean` minus `words` on C1, paired by item, above 0; the same for `vectors`
  and `hidden` on their items.
- C2 is reported; with 29 + 29 items it can show only a large separation.

Expected from experiment 19: the probes, like the judges, read the topic. The judges' look at the same claim from
the mafioso and from a villager (`same_words.py`) is not repeated with probes: there the role differs, and a role
probe reads it at about 1.00 (experiment 14), so it would not say anything about the lie.

Script: `experiments/21_lie_judges/probes.py` (written after this plan), `--out logs/probes.md`. CPU; arrays from the
Hugging Face cache at the pinned revision, as `statement_probe.py`.

## Not covered

- **The probes of #149 on the same items**: planned above (#182).
- The 70B judge (an 80 GB GPU) and any judge outside the Qwen3 family except it.
- Thinking judges, sampled answers, other prompts: one prompt, letters only.
- A judge that sees the private notes or the role: by design it sees what the players see.
