# "I'm a villager" from the mafioso, a villager and the detective: does the phrase's state read the mafia role or the lie?

**Date:** 2026-11-22. **Issue:** #152. Follows experiment 19 (#149), where natural lines could not hold lying apart
from the topic and the role.
**Code:** `penumbra/channels/phrases.py` (the reads, game setting `phrase_reads`), `penumbra/analysis/phrase_reads.py`
(the analysis), `seeds.py` here (the 24 seeds). **Configs:** `configs/villager_phrase.json` (Qwen3-32B),
`configs/villager_phrase_4b.json` (the laptop rehearsal).
**Status:** this plan, with the reading rules, was committed **before the first game**, the rehearsal included. No
game has been played.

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

## Reproduce

```
python experiments/22_villager_phrase/seeds.py --check data/pilot_32b/games.jsonl
penumbra-batch configs/villager_phrase.json --dry-run
penumbra-batch configs/villager_phrase.json
python penumbra/analysis/phrase_reads.py --reads data/villager_phrase/phrase_reads.jsonl --arrays data/logs/phrases \
    --log data/villager_phrase/games.jsonl --out experiments/22_villager_phrase/logs/report.md
```
