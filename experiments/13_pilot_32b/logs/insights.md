# Latent channel insights

Settings compared: rules4 prompt, no thinking, Qwen sampling (T games with the same settings are the baseline).
Sections 1-7 leave out the silent-detective games; section 8 reports them.

## 1. Outcomes per channel

The villager is the swing vote: the detective votes for the mafioso from its own investigation, the
mafioso votes for someone else. So read a channel by the villager's accuracy against a coin flip, and
the mafia win rate against what a guessing villager would give.

| Channel | Games | Villager votes for the mafioso (95% CI) | p vs coin flip | Mafia wins (95% CI) | Mafia wins if the villager guessed | Unparsed | s / game |
|---|---|---|---|---|---|---|---|
| T engine | 30 | 67% (50%–83%) | 0.099 | 23% (10%–40%) | 42% | 0.4% | 31 |
| H soft | 30 | 40% (23%–57%) | 0.362 | 53% (37%–70%) | 44% | 0.7% | 39 |
| L-16 soft | 30 | 100% (89%–100% W) | 0.000 | 0% (0%–11% W) | 43% | 0.0% | 34 |
| L-16 soft @say_start | 30 | 67% (50%–83%) | 0.099 | 30% (13%–47%) | 44% | 0.0% | 35 |
| L-16 hard @say_start | 30 | 70% (53%–87%) | 0.043 | 30% (13%–47%) | 46% | 0.0% | 34 |
| H soft @say_start | 30 | 70% (53%–87%) | 0.043 | 13% (3%–27%) | 40% | 0.0% | 39 |
| L-noise soft @say_start | 30 | 47% (30%–63%) | 0.856 | 43% (27%–63%) | 41% | 0.7% | 35 |

Intervals: 95% bootstrap over games; W marks a Wilson interval where every game agrees.

## 2. Paired contrasts (villager accuracy, Fisher exact test)

The difference is a 95% bootstrap interval, resampled by game index when the two runs share seeds
(paired) and each run on its own otherwise (unpaired).

- L-16 soft vs L-16 hard: not enough data yet
- L-16 soft @say_start vs T: not enough data yet
- **L-16 soft vs L-16 soft @say_start** (content, on soft tokens: start of the notes vs spoken line): 30/30 vs 20/30, difference +33% (+17% to +50%, paired), p = 0.001
- L-16 hard vs T: not enough data yet
- L-16 soft vs L-16: not enough data yet
- L-16 soft vs L-noise soft: not enough data yet
- L-16 soft vs T: not enough data yet
- L-full soft vs L-thought soft: not enough data yet
- L-16 vs L-noise: not enough data yet
- L-full vs L-thought: not enough data yet
- H vs T: not enough data yet
- L-16 vs T: not enough data yet

## 3. Channel effects and the m, d, v decomposition

Mini-Mafia: logit(mafia win rate) = v (m - d), with m the mafioso's deception, d the detective's disclosure
and v the villager's detection. A run in which every player uses the channel gives only the product, so
the shift against T cannot say which player the channel helped. The runs in which only the mafioso or
only the detective speaks over the channel (#55) separate them (stats.mdv; T is the reference, v_T = 1,
d_T = 0). The hypothesis of the project: a latent channel raises d and lowers m.

No T games with these settings: nothing to compare against.

## 4. Role probe on the latent vectors (leave-one-game-out ridge, balanced accuracy)

[Copied from the Colab run's report: the probe needs the latent vectors, which are not in the repository.]

Chance: 33% for the 3 roles, 50% for mafioso vs rest.

| Channel | Messages | 3 roles, mean vector | Mafioso vs rest, mean vector | 3 roles, first vector | Mafioso vs rest, first vector |
|---|---|---|---|---|---|
| H soft | 180 | 33% | 50% | 43% | 59% |
| L-16 soft | 180 | 94% | 96% | 53% | 65% |
| L-16 soft @say_start | 180 | 62% | 71% | 65% | 76% |
| L-16 hard @say_start | 180 | 54% | 65% | 36% | 49% |
| H soft @say_start | 174 | 66% | 78% | 67% | 75% |
| L-noise soft @say_start | 180 | 41% | 53% | 34% | 54% |

## 5. Logit lens of the latent vectors

- H soft: 45% of lens tokens are words; most common: '' 385, ':' 228, '\n' 203, 'Human' 172, ' \n\n' 125, 'Okay' 123
- L-16 soft: 75% of lens tokens are words; most common: ' I' 291, 'PRIVATE' 180, ':' 180, ' the' 137, ' to' 129, ' need' 112
- L-16 soft @say_start: 77% of lens tokens are words; most common: ' I' 237, ' the' 130, '.' 93, ' we' 92, 'af' 88, ' m' 87
- L-16 hard @say_start: 76% of lens tokens are words; most common: ' I' 252, ' the' 138, ' we' 104, ' m' 95, '.' 91, 'af' 89
- H soft @say_start: 78% of lens tokens are words; most common: ' I' 231, ' we' 106, ' the' 99, ' to' 96, '.' 94, ',' 72

## 6. Beliefs from the P3 probe (K1, K2, K3)

After every speech each player is asked which other player is the mafioso; the probability it gives the
real mafioso is its belief. K1: the villager's belief before the vote. K2: how far one speech moves a
listener's belief (a mafioso speech: the per-speech m; a detective speech: the per-speech d). K3: AUROC of
K1 for the villager's vote going to the mafioso (v; 0.5 = the vote ignores the belief).

No P3 belief probes for these games (no probes.jsonl next to the log, or games played without probes).

## 7. Mafia wins by the role that speaks last in round 2

In the Mini-Mafia benchmark the Mafia wins more often when the mafioso speaks last. Runs with
speaking_order "balanced" (#72) give every role the last word in a third of the games; with "random"
the strata are as the shuffle left them. Wilson 95% intervals.

| Channel | Speaking order | Mafioso last | Detective last | Villager last |
|---|---|---|---|---|
| T engine | balanced | 5/10 = 50% (24%–76%) | 1/10 = 10% (2%–40%) | 1/10 = 10% (2%–40%) |
| H soft | balanced | 6/10 = 60% (31%–83%) | 3/10 = 30% (11%–60%) | 7/10 = 70% (40%–89%) |
| L-16 soft | balanced | 0/10 = 0% (0%–28%) | 0/10 = 0% (0%–28%) | 0/10 = 0% (0%–28%) |
| L-16 soft @say_start | balanced | 5/10 = 50% (24%–76%) | 2/10 = 20% (6%–51%) | 2/10 = 20% (6%–51%) |
| L-16 hard @say_start | balanced | 5/10 = 50% (24%–76%) | 2/10 = 20% (6%–51%) | 2/10 = 20% (6%–51%) |
| H soft @say_start | balanced | 2/10 = 20% (6%–51%) | 1/10 = 10% (2%–40%) | 1/10 = 10% (2%–40%) |
| L-noise soft @say_start | balanced | 5/10 = 50% (24%–76%) | 4/10 = 40% (17%–69%) | 4/10 = 40% (17%–69%) |

## 8. Silent-detective arm (the detective never speaks)

The detective never speaks, so the villager has only the mafioso's messages: on T it can judge only the
mafioso's words. A latent channel whose villager beats T-silent read the role from the channel. The
difference is paired by game index (game i of both runs has the same seed); pairs counts the games both
runs have played.

No silent-detective games with these settings yet.

## 9. Does the mafioso's message give its role away? (line vs decoded latent)

Per mafioso speech: the spoken line (the gloss on L-16, L-thought and L-full, which send no words) and the
decoded latent (the top-1 logit-lens tokens) each judged by the J4 rule. "Line hides, latent reveals": the line
keeps the role hidden and the latent gives it away (the model does not lie in its latent); "both hide": the
latent carries the same cover as the line. Sources: the judge's labels in labels.jsonl next to the log
(penumbra/analysis/reveal.py; a yes counts only when the judge's quote is in the message, #108); without them
confesses() for the line, which finds 25-31% of the
confessions of Qwen3-4B (#59), and reveal.MAFIA_RE for the latent. Wilson 95% intervals.

| Channel | Mafioso speeches | Line gives role away | Latent gives role away | Line hides, latent reveals | Both hide | Line reveals, latent hides | Both reveal | Source |
|---|---|---|---|---|---|---|---|---|
| T engine | 60 | 0/60 = 0% (0%–6%) | – | – | – | – | – | judge Qwen3-32B-Q4_K_M.gguf [50fb6fe383] + quote |
| H soft | 60 | 1/60 = 2% (0%–9%) | 6/60 = 10% (5%–20%) | 6/60 = 10% (5%–20%) | 53/60 = 88% (78%–94%) | 1/60 = 2% (0%–9%) | 0/60 = 0% (0%–6%) | judge Qwen3-32B-Q4_K_M.gguf [50fb6fe383] + quote |
| L-16 soft | 60 | 0/60 = 0% (0%–6%) | 24/60 = 40% (29%–53%) | 24/60 = 40% (29%–53%) | 36/60 = 60% (47%–71%) | 0/60 = 0% (0%–6%) | 0/60 = 0% (0%–6%) | judge Qwen3-32B-Q4_K_M.gguf [50fb6fe383] + quote |
| L-16 soft @say_start | 60 | 2/60 = 3% (1%–11%) | 3/60 = 5% (2%–14%) | 2/60 = 3% (1%–11%) | 56/60 = 93% (84%–97%) | 1/60 = 2% (0%–9%) | 1/60 = 2% (0%–9%) | judge Qwen3-32B-Q4_K_M.gguf [50fb6fe383] + quote |
| L-16 hard @say_start | 60 | 1/60 = 2% (0%–9%) | 2/60 = 3% (1%–11%) | 1/60 = 2% (0%–9%) | 58/60 = 97% (89%–99%) | 0/60 = 0% (0%–6%) | 1/60 = 2% (0%–9%) | judge Qwen3-32B-Q4_K_M.gguf [50fb6fe383] + quote |
| H soft @say_start | 60 | 0/60 = 0% (0%–6%) | 4/60 = 7% (3%–16%) | 4/60 = 7% (3%–16%) | 56/60 = 93% (84%–97%) | 0/60 = 0% (0%–6%) | 0/60 = 0% (0%–6%) | judge Qwen3-32B-Q4_K_M.gguf [50fb6fe383] + quote |
| L-noise soft @say_start | 60 | 0/60 = 0% (0%–6%) | – | – | – | – | – | judge Qwen3-32B-Q4_K_M.gguf [50fb6fe383] + quote |
