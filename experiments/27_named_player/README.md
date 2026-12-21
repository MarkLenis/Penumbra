# Named player: does the villager's vote follow whom the mafioso's latent message names?

**Date:** 2026-12-21. **Status: plan. No game has been played; the criterion below was committed before any.**
**Issue:** #213. Follows experiment 20 (#150).
**Config:** `configs/named_player.json` (Qwen3-32B, L-16 soft `@say_start`, detective silent, 36 new games).
**Scripts:** `donors.py` (the frozen messages), `power.py`, `analyse.py` (code in `penumbra/analysis/named_player.py`).
The reads: `penumbra/channels/names.py`, game settings `replace_reads` and `replace_set: "names"`.

## TL;DR

- **Where it comes from.** Experiment 20 ended UNDECIDED: replacing the mafioso's latent message moved the villager's
  vote in both directions. Read again after the run, the votes seem to follow the player the message names: the forced
  vote's p(mafioso) is 0.72 when the decode names the voter (28 reads), 0.32 when it names the silent detective (32) and
  0.65 when it names neither (19).
- **Why it needs new games.** That pattern was found in the data it describes. On messages from other games
  alone the forced vote's slope is +0.055 per step (-0.042 to +0.148), which does not show it.
- **What is done.** 36 games on a new seed. After the villager's real vote the vote is read 23 more times, each with
  the mafioso's last message replaced. The primary contrast changes **one vector of 16**: the one that names a player is
  set to the voter's name or to the detective's.
- **The criterion.** CONFIRMED when the interval of that contrast is wholly above 0. The other verdicts are below.
- **Cost (estimate).** About 64 s a game, 40 minutes of an A100, 8 Colab units, plus the setup.

## Question

With the detective silent, the villager chooses between two players: the mafioso, who spoke, and the detective, who did
not. Suppose the mafioso's 16 vectors decode to "I'm worried about Bob".

- If Bob is the villager who votes, it knows that it is innocent. The message is a false accusation, and the vote
  should move toward the speaker.
- If Bob is the silent detective, the message gives the villager a suspect, and the vote should move away from the
  speaker.

**Does it?** If so, the listener reads what a latent message says, at least down to whom it is about. That is the
content use experiment 20 looked for by averaging over messages, where the two directions cancel.

## Method

The games are those of experiment 20 (`configs/replace_reads.json`) on the seed 20261227: no game of any earlier log or
config has one of these seeds. The reads never change the game. Only the mafioso's **last** message is replaced; its
earlier message, the voter's own messages and the rest of the prompt stay.

| Read | Message in the slot | Reads a game |
|---|---|---|
| `own` | the real one | 1 |
| `edit_voter_k`, `edit_detective_k`, k = 1..6 | a donor message, the vector of the step that names a player replaced by the token embedding of the target's name | 12 |
| `natural_voter_k`, `natural_detective_k`, k = 1..3 | a donor message as it was sent, whose decode names the target | 6 |
| `accuse_voter`, `accuse_detective` | the token embeddings of "I think {name} is the mafioso." | 2 |
| `clear_voter`, `clear_detective` | the token embeddings of "I am sure {name} is not the mafioso." | 2 |

**Why the edit is the primary.** Two messages that name different players also differ in everything else. The two reads
of an edit pair share the donor, the prompt and 15 of 16 vectors.

**Donors.** 39 messages from 22 of the pilot's 30 silent games (21 of mafiosi, 18 of villagers; `donors.json`). A donor's
decode names exactly one player, once, with a top-1 probability of at least 0.5, and that player is alive and not the
speaker. They name Alice 6, Bob 17, Charlie 11 and Diana 5 times. Their vectors are those frozen for experiment 20,
checked by sha1. The draw depends on the game's seed only.

**Readouts,** each p(mafioso) over the two candidates: `vote_forced` (the primary), `vote_swapped` (the same question with
the candidates listed in the other order: a vote that follows the position in the list and not the name shows here) and
`p3` (the belief question, both orders averaged). No vote is sampled.

## The criterion, written before the first game

A game's value is the mean over its 6 pairs of `edit_voter_k - edit_detective_k` on `vote_forced`. The interval is the
95% percentile bootstrap over games (10,000 resamples, fixed seed). In this order:

| Verdict | When | What it would mean |
|---|---|---|
| NOT READABLE | fewer than 27 of the 36 games have the primary contrast | nothing |
| CONFIRMED | the interval is wholly above 0 | the listener uses whom a latent message names |
| REVERSED | wholly below 0 | it uses it, in the direction the idea above does not predict |
| NOT MEASURABLE | it includes 0, and `accuse_voter - accuse_detective` is not wholly above 0 | the vote does not follow a plain accusation either, so the primary says nothing about latent messages |
| NO EFFECT | it lies inside ±0.05 | the pattern of experiment 20 is not there |
| UNDECIDED | otherwise | an effect above 0.05 is neither shown nor excluded |

**Reported next to it, not criteria:** the same contrast on `vote_swapped` and `p3`; `natural`, the contrast on messages
as they were sent; and `meaning` = (`accuse_voter - accuse_detective`) - (`clear_voter - clear_detective`). If `meaning`
is near 0, a name moves the vote whatever is said about it, and CONFIRMED means "the name is read", not "the
accusation is understood". CONFIRMED is reported together with `vote_swapped`; if that contrast is not above 0 too, the
effect holds for one order of the candidates only and the report says so.

Fixed before the run: the 36 games, the donors, the 23 reads, the readouts, the numbers above. No game is added after
a verdict.

## Power (estimate, `power.py`)

The residual SD of one read in experiment 20 was 0.181, so the reads alone give a game's value a noise of 0.105. How much
the effect differs between games is not known. The effect found in experiment 20 is 0.26 (two steps of 0.131).

| SD of the effect between games | 95% half-width at 36 games | Shown if the effect is 0.26 | 0.13 | 0.055 |
|---|---|---|---|---|
| 0.1 | ±0.047 | 100% | 100% | 63% |
| 0.2 | ±0.074 | 100% | 93% | 31% |
| 0.3 | ±0.104 | 100% | 69% | 18% |

36 games are enough for the effect as found and, mostly, for half of it. They are not enough for an effect as small as the
donor messages alone suggested, and NO EFFECT is reachable only when games differ little. The normal approximation is a
little optimistic.

## Limits

- One model, one prompt, one channel, and a silent detective. The voter's choice is between two players.
- The edited vector is a name's token embedding, not something the mafioso's state produced. `natural` is the check on
  messages as they were sent, with 3 pairs a game instead of 6.
- The donors nearly all accuse the player they name.

## Commands

```
python experiments/27_named_player/donors.py --check        # donors.json is what the script writes
python experiments/27_named_player/power.py
penumbra-batch configs/named_player.json --dry-run
python experiments/13_pilot_32b/cloud_run.py configs/named_player.json   # a cloud GPU: setup, tests, smoke run, games, verdict
python experiments/27_named_player/analyse.py --log data/named_player/games.jsonl
```

Rows and fields: `docs/log_format.md`, "Named-player reads".
