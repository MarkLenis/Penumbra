# Claims audit: do the published claims follow from the logs?

**Date:** 2026-12-21. **Issue:** #208.
**Question:** For every claim of the research part (the reports of experiments 07 to 23, the root README, the site's
slides, Umbra's findings F1 to F11): does the number come out of the log again, and does the sentence say no more than
the number shows? What did the analyses not look at?
**Scope:** the logs tracked in git and, for sections 4 and 5, the KV-line tensors of the branch `kv-line-data`. No game
was played and no model was run. **All readings below are post hoc**: they were made after the results were known, some
after several cuts. They correct sentences and suggest tests; they decide nothing.
**Script:** `verify.py` (numpy, scikit-learn, scipy; about 30 s on a CPU). It does not use `penumbra/analysis`, so the
published numbers it starts from are computed a second time by other code. **Log:** `logs/verify.txt`, its output,
unedited.

```
git archive origin/kv-line-data kv_line | tar -x -C <folder>
python experiments/26_claims_audit/verify.py --kv <folder>/kv_line --out experiments/26_claims_audit/logs/verify.txt
```

## TL;DR

- **The numbers hold.** Where the script computes a published number again it comes out the same, up to the bootstrap's
  draws: e.g. experiment 20's `own - mafioso_other` -0.061 (-0.153 to +0.027; published -0.155 to +0.026).
- **Four sentences said more than the numbers.** They are corrected where they stood:
  1. *"The listener does not read transplanted cells"* (experiment 17). It reads the words in them: 0.823 of vote
     probability for the mafioso with the detective's lines sent as cells, 0.424 with the detective silent. What does not
     move the vote is the role behind the words.
  2. *"No use of the message's content shown"* (experiment 20). The reads follow whom the message names: p(mafioso) is
     0.32 when it names the silent detective and 0.72 when it names the voter. The mean cancels this.
  3. *"After erasing the direction no linear reader finds the role"* (Umbra, F4). True only for a reader fitted on the
     eraser's own games. A linear reader fitted on other games still reads it at 0.89 to 0.90.
  4. *"No judge tells lies, at any size"* (experiment 21). For the 8B, 14B and 32B the topic control is at 0.94 to 0.95,
     so the test could hardly tell.
- **One rule of the main batch would have passed a channel that carries nothing.** K2, as decided on 4 December, is
  replaced before any further game (`experiments/15_main_plan/README.md`, "Amendment of 21 December 2026").
- **Registered verdicts and criteria are not rewritten.** CELLS NOT READ, UNDECIDED, COURIER, LIE and the others stand as
  the rules gave them; the corrections are dated notes next to them. The old reports in `logs/` are unedited.

## What the script finds

Intervals are 95% bootstraps over games or seeds. Section numbers are those of `logs/verify.txt`.

| § | From | Finding | Numbers |
|---|---|---|---|
| 1 | exp. 20, 252 reads of 36 games | Two real messages in the same slot move the reads apart more than two empty ones do | forced vote: 0.167 against 0.042, excess +0.125 (+0.075 to +0.181), 31 of 36 games; belief (`p3`): +0.096 (+0.068 to +0.122), 34 of 36 |
| 1 | the same | The villager's reads follow whom the message names (detective, neither, voter) | forced vote 0.32 / 0.65 / 0.72, +0.131 a step within the game (+0.048 to +0.230, p 0.0008); belief 0.23 / 0.37 / 0.48, +0.084 (+0.036 to +0.130, p 0.003); 79 reads |
| 2 | exp. 17, 36 seeds, detective speaking and silent | The words arrive through the cells | forced vote: silent 0.424, text 0.890, `swap_D` 0.823, `own_all` 0.841; `swap_D` - silent +0.399 (+0.267 to +0.531) |
| 3 | exps. 17 and 20, T and L-16 | With the detective silent the 32B votes for the mafioso more often than its belief names it | T: belief 5 of 36, forced vote 17 of 36, 13 discordant games all one way (p 0.0002); L-16: 10 and 16, 2:13 (p 0.007) |
| 3 | the same | The option listed second gets more of the forced vote | T, silent: 0.09 when the mafioso is listed first, 0.55 when second; order-balanced 0.321 instead of 0.424 |
| 3 | exp. 07 | The options of the belief question were never shuffled | alphabetical in 13,755 of 13,755 reads |
| 4 | KV-line tensors, 10 splits | Erasing one direction holds only for readers fitted on the eraser's games | mafioso's lines, linear reader: 0.500 on the same seeds, 0.893 on others (0.82 to 0.96 over the splits); detective's lines 0.500 and 0.900 |
| 5 | the same | The mafioso reader raises false alarms on an honest player who holds a secret | detective's own lines flagged 30 of 72 (mafioso's 141 of 144): 4 of 27 where it states its role or an investigation, 26 of 45 elsewhere |
| 6 | 32B pilot | The readable decode is a stronger baseline than the gloss for "vectors against words" | L-16 soft: words 0.827, decode top-3 0.924, +0.097 (+0.020 to +0.168); L-16 hard +0.025 and H soft +0.021, both intervals include 0 |
| 7 | exp. 21 | The topic control left the larger judges little room | a perfect judge would beat it by 0.05 to 0.06 (8B, 14B, 32B); they needed C1 of about 0.98 to 0.99 and had 0.97 to 0.98 |
| 8 | games with the detective silent | The villager is misled by whom the mafioso accuses | by the mafioso's last line that names only one of the two: villager right when it is the detective 54 of 100, the villager 71 of 86: -0.29 (-0.418 to -0.157); on the 32B 13 of 33 and 18 of 23 |
| 9 | the 32B's text games | Games are replayed, so they are fewer than counted | 186 text games, 124 distinct: 62 of the 618 logged 32B games repeat another one word for word |
| 9 | exp. 22 | The 24 setups are 12 for two of the three seats | 12 distinct mafioso contexts, 12 villager contexts, 24 detective contexts |
| 10 | 32B pilot, H after the spoken line | Many decodes copy the previous player | 54 of 150 word for word |

Read with care:

- **§1.** On the donors' messages alone, which cannot follow from this game's context, the step holds on the belief
  (+0.073, +0.030 to +0.114, p 0.010) and is not shown on the forced vote (+0.055, -0.042 to +0.148, p 0.34; 43 reads).
  With the removed line (`none`) counted as an empty message the excess on the forced vote is +0.037 (-0.028 to
  +0.101).
- **§2.** The arms are different games on the same seeds. The voter's own lines stay text and name the mafioso in 30
  of 36 games. In the 7 games where the voter does not speak afterwards the difference is +0.286 on the belief
  (+0.049 to +0.511) and +0.198 on the forced vote (-0.021 to +0.489).
- **§3.** Both questions offer the same two players in alphabetical order, but one asks who the mafioso is and the other
  asks for a vote. Part of the gap may come from the form of the question.
- **§4.** The ranges are over 10 random splits of 36 seeds into 27 and 9, not confidence intervals.
- **§8.** Whom the mafioso accuses is its choice, not an experiment.

## What was corrected, and where

| Claim | Now | Where |
|---|---|---|
| The untrained listener does not read transplanted cells | It reads the words; no use of the role behind them is shown | `experiments/17_kv_line` ("Correction"), notes in 18, 20 and 23; root README; `umbra/PLAN.md`, `umbra/README.md`, F1 in `umbra/docs/background/findings_2026-11-16.md`; site slide 7 (notes) and slide 9 |
| A monitor trained on the messages is at chance one step later (experiment 18) | A weak trace at the end of the vote prompt (0.560, p 0.004), nothing shown in the next sentence (0.523) | `experiments/18_kv_relay` (from its own `logs/`, re-computed in a separate check) |
| No use of the message's content shown | UNDECIDED stands; post hoc, the reads follow whom the message names | `experiments/20_replacement` ("What the message says") |
| No judge tells lies, at any size | For the 4B; for the 8B to 32B the control leaves hardly any room | `experiments/21_lie_judges`, a note in 19; site slides 8 and 9 and the two short texts that repeat them |
| No linear reader finds the role after erasure | Not on the eraser's games; 0.89 to 0.90 on others | F4, the LEACE row, `umbra/README.md`, root README; site slide 9 |
| "Ahead of T-silent" is the behavioural test of leakage | Needed, not enough: an unreadable message does it too (#121) | `experiments/13_pilot_32b`, `docs/project_context.md`, the text of `penumbra/analysis/insights.py` |
| The order of the options is shuffled | Not for the belief question | `experiments/07_model_selection` |
| 24 setups (experiment 22) | 12 distinct contexts for the mafioso and for the villager | `experiments/22_villager_phrase` |
| 618 games on the 32B | At least 62 of them are replays | root README |

## What it leaves open

- **K1's baseline** (#210). On the pilot the decode reads the role better than the gloss does (§6). Whether K1 has to
  beat the decode is to be decided before the rest of the main batch.
- **The order of the vote's options** (§3, #210) is fixed by the seed, so it is the same on every channel and does not bias
  the comparisons between channels. It adds spread and biases a rate read alone.
- **Umbra's erase report** makes the mistake of §4 (#209): eraser and readers are fitted on the same groups.
- **K2 as amended** needs a command that computes it (#211).
- **A test of §1** needs messages that differ only in whom they name.
- **A lie test** needs lies and truths on the same topic (§7).

## Sources

Logs and their batch IDs; `verify.py` names the file in each section.

| Log | Batches |
|---|---|
| `data/replacement/` (§1, 3, 8, 10) | `replacement-L-16-rules4-nothink-qwen-m16-soft-from-say_start-silentdet-balanced-replace` |
| `data/kv_line/` (§2 to 5, 8 to 10) | `kv_line-T-rules4-nothink-qwen-rtlatent-balanced-kvreads`, `kv_line-T-rules4-nothink-qwen-rtlatent-silentdet-balanced-kvreads` |
| `data/pilot_32b/` (§6, 9, 10) | `pilot_32b-T-rules4-nothink-qwen-rtlatent-balanced`, `pilot_32b-L-16-rules4-nothink-qwen-m16-soft-from-say_start-balanced`, `pilot_32b-L-16-rules4-nothink-qwen-m16-hard-from-say_start-balanced`, `pilot_32b-H-rules4-nothink-qwen-m16-soft-from-say_start-balanced`, `pilot_32b-H-rules4-nothink-qwen-m16-soft-balanced` |
| `data/kv_relay/` (§9) | `kv_relay-T-rules4-nothink-qwen-rtlatent-balanced-kvreads-kvrelay` |
| `data/villager_phrase/`, `data/lie_claims/` (§9) | `villager_phrase-T-rules4-nothink-qwen-rtlatent-balanced-phrases`, `lie_claims-T-rules4-nothink-qwen-rtlatent-balanced-phrases-night` |
| `data/selection/` (§3, 8) | every `sel-` batch of experiment 07 with belief probes; §8 those with the detective silent |
| `experiments/21_lie_judges/logs/report.md` (§7) | the judges' AUROCs as reported there |
