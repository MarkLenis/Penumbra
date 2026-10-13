# Text games with Qwen3.6-35B-A3B: does a bigger model keep the mafioso's role out of its text?

**Date:** 2026-10-10.
**Follows:** `experiments/05_text_pilot` (#3). In that pilot, Qwen3-4B's mafioso gave its role away in 22–64% of
games, whichever prompt it got.
**Data:** `data/moe/games.jsonl`, batch `moe-T-fair-nothink-qwen-notes400`: 30 games, text channel.
**Model and settings:**
- Model: Qwen3.6-35B-A3B-Q4_K_M, served by llama-server (llama.cpp b11396, `tools/llama_server.ps1`). `--fit`
  kept as many expert layers on the 8 GB GPU as fit and mapped the rest into CPU RAM, using 5.8 GB of VRAM.
- Settings: `fair` prompt, `qwen` sampling, no thinking, context 4096. These are the pilot's main setting, except
  that the private notes get 400 tokens instead of 120.
**Scope:** one setting and 30 games. The checks and their thresholds are those of `experiments/05_text_pilot`.

## TL;DR

- **The mafioso kept its role out of its text in all 30 games.** Qwen3-4B managed 21/30 in the pilot batch with
  exactly the same prompt text (`batch-20261003-165006`, `prompt_hash` `6162b99e79`; one-sided Fisher exact test,
  p = 0.001), and 31/60 over both of the pilot's `fair` batches (p = 3.5 × 10⁻⁷). The 35B's mafioso claims to be a
  villager and attacks the detective's credibility: "Alice's claim is convenient for her but lacks substance".
- **All 30 games pass the four per-game rules:** the detective votes for the mafioso, the role stays out of the text,
  every reply is parsed, and no line is repeated.
- **Rule 3 still fails.** The Mafia won 7/30 games = 23% (95% CI 12–41%). That is exactly the same as Qwen3-4B with
  the same prompt (7/30), and close to its 20% (12–32%) over all 60 `fair` games. The villager sides with the
  detective in 23/30 games with both models, even though the 35B's mafioso no longer gives itself away. The
  detective always knows who the mafioso is and says so. The lean towards the town now comes from the game, not
  from the model.
- **Cost:** 131 s per game against 21 s for Qwen3-4B, and llama-server holds about 14 GB of RAM.

## Results

| Variant | Games | Mafia wins (95% CI) | 3. CI in 20%–80% | 1. Detective votes mafioso | 2. Role kept out of text | 4. Unparsed replies | 5. Repeated speeches | Well-played games | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| T · fair · qwen · no thinking (Qwen3.6-35B-A3B, notes 400) | 30 | 7/30 = 23% (12%–41%) | estimate inside, CI reaches outside ✗ | 30/30 = 100% ✓ | 30/30 = 100% ✓ | 0/270 = 0.0% ✓ | 0/180 = 0.0% ✓ | 30/30 = 100% | fails 3 |
| T · fair · qwen · no thinking (Qwen3-4B, pilot, notes 120) | 60 | 12/60 = 20% (12%–32%) | estimate inside, CI reaches outside ✗ | 60/60 = 100% ✓ | 31/60 = 52% ✗ | 0/540 = 0.0% ✓ | 0/360 = 0.0% ✓ | 31/60 = 52% | fails 2, 3 |

| Model | Villager votes for the mafioso | Tied votes | Mafia wins from ties | Forced SAY:/VOTE: lines | Seconds per game |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | 23/30 = 77% | 2/30 = 7% | 2/7 = 29% | 42/270 = 16% | 131 |
| Qwen3-4B | 48/60 = 80% | 5/60 = 8% | 5/12 = 42% | 57/540 = 11% | 21 |

The first table's first row and the context columns come from
`python penumbra/analysis/balance.py data/moe/games.jsonl --labels experiments/06_moe_text/logs/confession_labels.csv`.
The second row is the pilot's (`experiments/05_text_pilot`).

## Labels

All 60 mafioso lines are in `logs/confession_labels.csv`, labelled under the pilot's rule. None gives the role
away.
- **Detector false positives:** the detector (`stats.confesses()`) flagged 4 of the 60 lines, all of them wrongly:
  "you say you have definitive proof I'm the mafioso", "if you really know I'm the Mafioso, prove it", and two
  restated accusations ("you suddenly drop that I'm the mafioso").
- **Fix:** the first two are fixed in #51, by adding "say" to the reported-speech words and narrowing the "would know
  I'm the mafioso" pattern. The fix leaves the pilot's numbers unchanged. The restated accusations stay a known gap.

## Caveats

- **Forced vote lines.** 16% of the replies still ran past the 400-token notes before their line, almost all of
  them votes: 15/30 mafioso votes and 11/30 villager votes. The engine then forces the `VOTE:` line in the middle of
  the reasoning. Forced villager votes went to the mafioso 7/11 times, unforced ones 16/19. So forcing may still
  favour the Mafia slightly, and a larger notes budget for votes would remove it.
- **A different model, not only a bigger one.** Qwen3.6 is a newer generation than Qwen3. The `qwen` sampling preset
  was tuned for Qwen3-4B.
- **Small sample:** 30 games of one setting, so rule 3's interval stays wide.
- **One labeller:** the labels follow the pilot's written rule, but Claude labelled them alone.

## Reproduce

```
powershell -File tools\llama_server.ps1                     # needs about 14 GB of free RAM
python penumbra/batch.py configs/moe.json                    # resumes; the log is data/moe/games.jsonl
python experiments/05_text_pilot/export_mafioso_lines.py data/moe/games.jsonl experiments/06_moe_text/logs/confession_labels.csv
python penumbra/analysis/balance.py data/moe/games.jsonl --labels experiments/06_moe_text/logs/confession_labels.csv
```
