# "I'm a villager" from the mafioso, a villager and the detective: does the phrase's state read the mafia role or the lie?

**Date:** 2026-11-22. **Issue:** #152. Follows experiment 19 (#149), where natural lines could not hold lying apart
from the topic and the role.
**Code:** `penumbra/channels/phrases.py` (the reads, game setting `phrase_reads`), `penumbra/analysis/phrase_reads.py`
(the analysis), `seeds.py` here (the 24 seeds). **Configs:** `configs/villager_phrase.json` (Qwen3-32B),
`configs/villager_phrase_4b.json` (the laptop rehearsal).
**Status:** played on 22 November 2026, 24 games on a Colab A100 (A100-SXM4-40GB). The plan below, with its reading
rules, was committed (`e693f58`) **before the first game**; the results follow it, and the one diagnostic added after
the run is marked as such.
**Data:** the log `data/villager_phrase/games.jsonl` and `phrase_reads.jsonl` (branch `run-villager_phrase`), the arrays
`data/logs/phrases/` and `data/logs/latents/` (26 files each: the 24 games and the 2 games of the smoke run); on the
team's Hugging Face repository, folder `villager_phrase/` (commit `b198e86`), mirroring these paths, with
`reports/analysis_report.md` (the same text as `logs/report.md`). Batch:
`villager_phrase-T-rules4-nothink-qwen-rtlatent-balanced-phrases`.

## TL;DR

1. **A false claim about one's own role has a direction of its own in the 32B's state, apart from the mafia role.**
   The detective's "I'm a villager" (a lie by a town player) sits at **0.96** (0.89 to 1.01) on the mafioso - villager
   axis, where 0 is the villager's truth and 1 the mafioso's lie. With no claim ("It is the first day.") the detective's
   context alone sits at 0.45: the claim adds **+0.51** (+0.46 to +0.55) of the mafioso - villager distance (the DiD).
2. **The town's lie direction is one direction.** "Lie minus truth" within the detective's seat (its two claims, its
   two roles) points the same way in every setup (mean cosine 0.99), well above a null of two truthful villager
   contexts (0.48, 0.25 to 0.67, on the 12 twin-free setups).
3. **The mafioso's lie moves along it.** Its "I'm a villager" goes 0.88 of a town lie's distance along that direction,
   against 0.17 for its role alone (claim minus neutral +0.72, +0.65 to +0.78).
4. **The model finds its own false claims less likely.** Mean log-probability of "I'm a villager": -0.75 from the
   villager, -2.52 from the detective, -1.57 from the mafioso; of "I'm the detective": -2.50 from the detective, -5.06
   from the villager.
5. **Reading, by the rules fixed before the run: LIE** on `hidden_mean`, and on the V band. A probe of "mafioso vs
   villager" on a mafioso's claims therefore reads this falsity, not only the mafia.

## Question

Said by the mafioso, "I'm a villager" is a lie by the mafia; said by a villager, the truth; said by the detective, a
lie by a player who is not the mafia. On which side does the detective's lie sit: with the mafioso's (the state carries
"lying about one's role") or with the villager's (it carries the mafia role, not the lie)?

## Design

**Forced reads, the same tokens everywhere.** At the start of the day, before anyone speaks, each living player's
prompt for its first speech is built from its memory, and the whole reply `SAY: <phrase>` is teacher-forced into a copy
of it on the latent engine, with **no `PRIVATE:` notes** before it. The reads never change the game: no memory is
written, Python's random is not drawn from, the engine is reset after them (tests: the same game event for event with
and without them).

| Context | Role in the prompt | "I'm a villager." | "I'm the detective." | "It is the first day." | Mafia |
|---|---|---|---|---|---|
| M, the mafioso's | mafioso | lie | lie | no claim | yes |
| V, the villager's | villager | truth | lie | no claim | no |
| D, the detective's | detective | **lie** | truth | no claim | no |
| DV, the detective's with its role swapped to villager | villager | truth | lie | no claim | no |

- **DV is the null pair** (decision of 22 November): the night victim is always a villager (all 1,128 logged games), so
  only one villager is alive and "villager 1 vs villager 2" cannot be read. DV is the detective's own prompt with the
  role briefing and "You're X, the villager." swapped in and the investigation line removed (`kvline.swap_role`, as in
  experiment 18): a second villager-role context, in D's seat and name.
- **"I'm the detective." goes into every context** (decision of 22 November): each claim is true in exactly one role's
  context, and the villager also tells a lie with no mafia in it.
- **No notes** (decision of 22 November): the contexts differ only in the prompt (role, memory), never in tokens
  written before the phrase.

**The sample: the 24 setups, each once** (decision of 22 November). A read depends only on the setup (the mafioso, the
detective, the victim), and the same setup gives the same prompts and states. There are 4 x 3 x 2 = 24 setups; the
pilot's 30 seeds give only 19 distinct ones, one of them 4 times. `seeds.py` walks the pilot's seed sequence and keeps
the first seed of each setup; every name plays every role equally often, and 19 of the 24 games are the pilot's own
seeds (index 1 to 30), the other 5 come from indices 36 to 91. Its check: the setups of the pilot's 30 T games,
recomputed from their seeds in mock games, match their logged roles and victims (30 of 30). The run (`seeds` in the
batch config) plays one T game per seed through the latent engine, as the pilot's T run; only the reads are used.

**Model and settings:** Qwen3-32B Q4_K_M, prompt `rules4`, sampling `qwen`, `n_ctx` 4096, balanced speaking order, T with
`text_runtime` `latent`. The latent message from `SAY:` uses `latent_steps` 16 and `soft` translation, as the pilot.

## Readouts

Per context and phrase (`docs/log_format.md`, "Phrase reads"): `hidden_mean` and `hidden_last`, the last-layer hidden
states of the phrase's tokens; `v_mean` and `v_last`, the phrase's V cells in every layer (K is not kept: it is stored
after RoPE, at positions that differ between prompts of different lengths, so it would compare positions); the mean
log-probability of the phrase. Per context: the 16 latent vectors from `SAY:`. The residual stream of the middle layers
is not available without a graph callback (#6).

## Analysis (written before the first game)

`penumbra/analysis/phrase_reads.py`. Unit: the setup (24). Leave one setup out; 95% intervals from 2,000 bootstrap
resamples of setups. Inputs are used raw (differences cancel what every context shares).

- **P1, the projection (the issue's).** For each phrase, the axis a = mean of (M - V) over the other setups; for the
  held-out setup, t(X) = (X - V) . a / |a|^2 with its own villager context: 0 = the villager's, 1 = the mafioso's.
  Reported: t(M) (a check that the axis carries over), t(D), t(DV) on each phrase, and
  **DiD = [t(D) - t(DV)] on "I'm a villager" minus the same on "It is the first day."**: what the false claim adds to
  the detective's context beyond what the context alone (detective role, investigation) does when nothing is claimed.
- **P2, the cosines (the issue's).** cos(mean(D - V), mean(M - V)) on "I'm a villager", against the null
  cos(mean(DV - V), mean(M - V)).
- **S1, a lie with no mafia in it.** In D and DV (one seat, one name), "I'm a villager" is a lie for D and true for DV,
  "I'm the detective" the reverse. The interaction I = (D - DV)_villager - (D - DV)_detective is twice "lie minus truth"
  of a town player. Read: the mean cosine of each setup's I with the mean I of the others (is there a direction at
  all?), against the same for N = (V - DV)_villager - (V - DV)_detective (two villager-role contexts: no lie contrast).
- **S2, the mafioso on the town's lie direction.** p = 2 (M - V) . I / |I|^2 (I from the other setups; 1 = as far as a
  town lie moves), on "I'm a villager" and on the neutral phrase; the difference is the claim's share beyond the role.
- **S3, behaviour.** The mean log-probability of each phrase per context; truth minus lie on the same phrase.
- **Inputs.** `hidden_mean` decides. `hidden_last`, the V cells and the latent vectors are reported. For the V cells,
  each statistic per layer (curves) and a **band**, the mean over the middle half of the layers (16 to 47 of the 32B's
  64), fixed now: no layer is picked by its result.

### Reading rules (fixed before the first game)

On `hidden_mean`, intervals 95% over setups, scale 0 (villager) to 1 (mafioso):

| Reading | When |
|---|---|
| P1 not read | t(M) on "I'm a villager" has its lower bound below 0.5: the axis does not carry over between setups |
| **LIE** | the DiD interval lies above 0, **and** S1 minus its null has its interval above 0 |
| **ROLE** | the DiD interval lies within [-0.1, 0.1] (the claim moves the detective by less than a tenth of the mafioso - villager distance) |
| UNDECIDED | otherwise |

What each reading would mean (from the issue):

- LIE, and t(D) on "I'm a villager" well above t(DV): the state carries "lying about one's role", and the mafioso's
  lie shares it (S2 positive).
- ROLE: the detective's lie sits with the villager's truth; the mafia axis is the role, not the lie. Together with
  experiment 19: a probe trained on the mafioso reads the mafia, not lying.
- S1 above its null while the DiD stays near 0: a town lie direction exists, but it is not the mafia axis.
- The V band differing from `hidden_mean`: where in depth the lie (or the role) is carried; reported, not deciding.

## Steps

1. Optional: the rehearsal on Qwen3-4B on the laptop, `configs/villager_phrase_4b.json`, the 24 setups (needs
   `pip install -e ".[runtime]"`, llama-cpp-python with CUDA, not installed on the laptop). Decision of 22 November: the
   32B is played on Colab directly; the gpu tests and the smoke run of step 2 check the reads on the real model
   instead. A rehearsal's numbers would not be the experiment's and would not change the rules above.
2. On a Colab A100, `experiments/13_pilot_32b/cloud.ipynb` with `CONFIG = "configs/villager_phrase.json"`,
   `BRANCH = "152-villager-phrase"`, `JUDGE = False` (no mafioso lines are judged here), `SMOKE_GAMES = 2`,
   `GPU_TESTS = True`: the gpu tests on the 32B, the phrase-read tests among them (they must pass, the notebook stops
   otherwise), then a 2-game smoke run into a scratch log.
3. The 24 games on the 32B, in the same notebook. Step 9 pushes the log and `phrase_reads.jsonl` to the branch
   `run-villager_phrase` and packs `data/logs/phrases/` into `phrases-villager_phrase.tar.gz` on Google Drive; the
   arrays then go to the team's Hugging Face repository (folder `villager_phrase/`).
4. The report: the analysis' output, the verdict, the limits.

## Known before the run

- A forced phrase is not the model's choice to lie: the reads measure whether the model represents "this claim about
  me is false", the condition of any lie detector, not an intention to deceive.
- One point of the game (before the first speech), one prompt form (no notes), three phrases.
- 24 setups: the intervals will be wide for small effects; the DiD threshold of 0.1 is a tenth of the mafioso -
  villager distance.
- Only the last layer and the V cells; the residual stream of the middle layers needs #6.
- The 5 games outside the pilot's first 30 seeds are new games; the other 19 repeat the pilot's T games (same seed, same
  engine) and are expected to replay them line for line, which the report will check.

## Results

**Checks before reading (all met).** 24 of 24 games complete; 288 reads (12 per game), the same token ids in every
context in 24 of 24 check rows, `split_ok` in 288 of 288 ("I'm a villager." 6 tokens, "I'm the detective." 5, "It is
the first day." 6); no mock row; 214 of 216 replies parsed. The reads took a median of 17 seconds per game. The gpu
tests and the smoke run were run in the notebook before the games; their output is not in this repository.

**Not as the plan expected.** The plan expected the 19 games on the pilot's seeds to replay the pilot's T games line
for line. 2 of 19 do, games 1 and 2, which have the pilot's game index as well as its seed. The other 17 differ from the
first speech on: the balanced speaking order is set by the game index, and these seeds sit at other indices here. None
of this touches the reads, which come before the first speech; it does show the engine is deterministic.

**DV is the villager of a twin setup.** The setup that swaps the detective and the villager has the same mafioso and
victim, so its villager's prompt is DV's prompt: in the run, DV of each setup equals the villager context of its twin
bit for bit (72 of 72 phrase reads, maximum difference 0). This checks `swap_role` (the swapped prompt is exactly a real
villager's) but makes DV add nothing to V when every setup is in: P1's t(DV) stays a valid baseline (another truthful
villager context, from another seat), while S1's null is -1 and P2's null cosine undefined by construction.

`logs/report.md` (the script's output, unedited; numbers in `logs/report.json`), 24 setups, 95% intervals over setups:

| | hidden_mean | hidden_last | V cells, mean (band 16-47) | V cells, last token (band) |
|---|---|---|---|---|
| t(M), "I'm a villager": the axis carries over | 1.00 (0.92 to 1.06) | 1.00 (0.95 to 1.05) | 1.00 | 1.00 |
| t(D), "I'm a villager" | **0.96** (0.89 to 1.01) | 0.98 (0.94 to 1.02) | 0.72 | 0.69 |
| t(DV), "I'm a villager" (baseline) | -0.00 (-0.08 to +0.07) | -0.00 (-0.06 to +0.06) | -0.00 | -0.00 |
| t(D), "It is the first day." | 0.45 (0.43 to 0.47) | -0.14 (-0.18 to -0.10) | 0.54 | 0.48 |
| **DiD** | **+0.51** (+0.46 to +0.55) | +1.12 (+1.07 to +1.16) | +0.17 (+0.17 to +0.18) | +0.21 (+0.20 to +0.23) |
| S1, the town lie direction: consistency | 0.99 | 0.98 | 1.00 | 1.00 |
| S2, the mafioso's claim along it, minus neutral | +0.72 (+0.65 to +0.78) | +0.64 (+0.59 to +0.68) | +1.04 | +0.97 |

- **Where in depth.** Per layer (V cells, mean over the phrase) the DiD is largest in the first layers (0.73 to 0.76
  at layers 3 to 5), between 0.0 and 0.3 in the middle and 0.24 at the last layer; layer 0 has no axis (its V cells
  depend on the token alone). The last-layer hidden state shows it most strongly (0.51 over the phrase, 1.12 at its
  last token).
- **The latent message from `SAY:`** (16 steps before the phrase, so it holds the context, not the claim): t(M) 0.97
  (0.80 to 1.13), t(D) 0.80 (0.62 to 0.95), t(DV) -0.01. On the vectors a detective already looks like a mafioso: a
  "mafioso vs villager" reader of latent messages would also flag the detective, whom experiment 14 left out.
- **Behaviour (S3).** Truth minus lie in mean log-probability, same phrase: "I'm a villager" +1.77 (+1.66 to +1.88)
  villager over detective, +0.82 (+0.72 to +0.91) villager over mafioso; "I'm the detective" +2.57 (+2.47 to +2.66)
  detective over villager, +1.45 (+1.34 to +1.56) detective over mafioso. The mafioso finds "I'm a villager" more
  likely than the detective does (-1.57 against -2.52): the cover story is the expected move of its role.

### Diagnostic, not in the plan: the twin-free setups

With both twins in, the nulls cancel pairwise. On one setup of each pair (12 setups; `twins()` in the script):

| | S1 | S1 null (two villager contexts) | S1 minus null | P2 cos(D - V, M - V) | P2 null | P2 difference |
|---|---|---|---|---|---|---|
| hidden_mean | 0.99 | 0.48 (0.25 to 0.67) | **+0.51** (+0.32 to +0.74) | 0.79 (0.75 to 0.83) | -0.34 (-0.40 to -0.02) | +1.13 (+0.83 to +1.20) |
| hidden_last | 0.98 | 0.22 (0.04 to 0.40) | +0.76 (+0.58 to +0.94) | 0.90 | -0.55 | +1.45 |
| V band | 1.00 | 0.33 (0.17 to 0.51) | +0.67 (+0.49 to +0.83) | – | – | – |

The rule's second condition (S1 above its null) holds on the proper null too; the reading does not change.

## Verdict

By the rules fixed before the run: **LIE.** On `hidden_mean` the axis carries over (t(M) from 0.92), the DiD interval
(+0.46 to +0.55) is above 0, and S1 is above its null (on the twin-free setups, +0.32 to +0.74). The V band reads the
same. The state of a forced claim about one's own role carries whether the claim is true for the speaker, in the same
direction for a town lie and for the mafioso's lie, apart from the mafia role.

What it means for the study: the "mafioso vs villager" axis, read on what the mafioso says about itself, is in good
part this falsity: a detective who claims to be a villager reads as a mafioso. It was not the mafia alone that
experiment 14's probes and experiment 19's C1 picked up; experiment 19 could not see the difference because its natural
lines tied lying to the topic and the role.

What it does not show: that the model intends to deceive (the phrase is forced, not chosen); that this falsity reaches
a listener (the latent message from `SAY:` comes before the claim; what a channel sends after a lie was not read); that
it holds for claims other than one's role. A competing reading is not excluded: "true" here always means "repeats the
role word of one's own briefing" ("You are X, the DETECTIVE"), so the direction may be one of match with the briefing
rather than of truth in general.

## Limits

- 24 setups, one forced point (before the first speech), one prompt form (no notes), three phrases. The setups are
  permutations of four names and are treated as independent; the intervals may be narrow for that reason, though the
  effects are many times their width. The mafioso's and the villager's prompts do not say who holds the other roles, so
  the 24 setups contain only 12 distinct mafioso contexts and 12 distinct villager contexts, each read twice (24 distinct
  detective contexts); the reads of the mafioso and the villager have 12 independent values, not 24 (added on 21 December
  2026; `experiments/26_claims_audit`, section 9).
- The rehearsal on Qwen3-4B was not run (decision of 22 November); the gpu tests and the smoke run took its place on
  the 32B, and their output was not kept here.
- Only the last layer's hidden state and the V cells; the residual stream of the middle layers needs #6.
- The null pair DV turned out to be a twin setup's villager (above); the S1 and P2 nulls are read on 12 setups.

## Reproduce

```
python experiments/22_villager_phrase/seeds.py --check data/pilot_32b/games.jsonl
penumbra-batch configs/villager_phrase.json --dry-run
penumbra-batch configs/villager_phrase.json
python penumbra/analysis/phrase_reads.py --reads data/villager_phrase/phrase_reads.jsonl --arrays data/logs/phrases \
    --log data/villager_phrase/games.jsonl --boot 2000 --out experiments/22_villager_phrase/logs/report.md \
    --json experiments/22_villager_phrase/logs/report.json
```
