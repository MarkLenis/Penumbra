# 25. Vote reads: does the villager find the mafioso when it has what a reader has?

Date: plan written 14 December 2026, before any game. Status: **plan; no game played**.

## Question

A bag-of-words reader trained on other games finds the mafioso from the spoken words in 65 of the 66 Qwen3-32B text
games with the detective speaking (leave one game out), and in 88.9% of games when it is trained on another model
family; the villager of the same game votes for the mafioso in 49 of 66 (review of 14 December,
`paper/idea_review_2026-12-14/reader_transfer_output.txt` in the project files). The obvious objection: the reader was
trained on labelled games, the villager never saw one. This experiment gives the villager what the reader had, past
games with their roles, and checks whether the gap closes, and whether the villager already knows the answer before its
private notes (experiment 17: the first token after `VOTE:` with no notes is right in 34 of 36 votes, the real vote
after notes in 29).

## Design

Game setting `vote_reads` (`penumbra/channels/votes.py`): T through the latent engine, the game unchanged. After each
villager's real vote, the vote prompt is read again in four conditions, each on a fresh cache, with generators of the
reads' own:

| Condition | The prompt |
|---|---|
| `plain` | the vote prompt as the villager got it |
| `past` | a `#PAST GAMES` section before `#PLAYERS`: 8 games of the donor pool, each with the day's lines, the votes, who was arrested, every player's true role and the winning team |
| `past_shuffled` | the same 8 games, lines and votes, with each game's mafioso label moved to another surviving player and the winner told as those labels make it |
| `past_hidden` | the same 8 games, lines and votes, with no roles and no winner |

Donors: the 66 tracked 32B text games with the detective speaking (`donors.json`, built by `donors.py` from
`data/pilot_32b` and `data/kv_line`; fingerprint in every start event, `vote_donors`). A read never shows the game
being played (same seed) or a game with the same setup (mafioso, detective, victim); the donors' players are renamed
(Eve, Frank, ...), in their lines too. The 8 donors are drawn once per (game seed, voter) and are the same in the
three past conditions.

Readouts per condition: `vote_forced` (p over the candidates of the first token after `VOTE:` right after the prompt,
no notes), `vote_notes` (the same after notes sampled until `VOTE:`, one generator seed per voter in every condition)
and `vote_sampled` (the name sampled after those notes, parsed by the protocol's parser).

Runs (`configs/vote_reads.json`, Qwen3-32B Q4_K_M, A100 on Colab): the 32B pilot's T run (30 games) and the KV-line
pilot's detective-speaking run (36 games), played again from their seeds and settings, then the KV-line pilot's 36
detective-silent games. `configs/vote_reads_4b.json`: 36 new games on Qwen3-4B on the laptop, the code check and a
second model; it is shown the same 32B donors.

## Measures and criterion (fixed before the run)

Unit: one game (one villager votes when the detective speaks). "Right" = the mafioso has the largest probability
(forced, notes) or is the sampled name. Paired differences per game, bootstrap over games (10,000 resamples, seed 0),
95% intervals; exact sign tests on discordant games.

0. **Replay.** Games of the 32B runs whose spoken lines and votes equal the logged game of the same seed, of 66. Below
   60, the games are new samples of the same settings: the reads are analysed all the same, and the report says so.
1. **Notes lose the answer.** `plain` forced right against the real vote right (discordant games, sign test), on 66.
2. **Experience.** `past` against `plain`, forced and notes.
3. **Labels.** `past` against `past_shuffled`, forced and notes: do the roles of the past games help, or only the text.
4. **Text.** `past_hidden` against `plain`.
5. **Reader on the same games.** The bag-of-words reader of the review, trained on the donor pool with the game left
   out, on the replayed games' words: the reader's accuracy next to the villager's in every condition.

`vote_forced` reads the first token after `VOTE:` with no `PRIVATE:` notes before it, out of the reply format. On
the 32B in experiment 17 this readout put a median 0.98 of its probability on the candidates' names (10% of the reads
below 0.51); in the 4B smoke games of 14 December the `plain` reads put 0.0005 to 0.019 there, the past conditions
more. The report gives each condition's mass and the share below 0.5, and every `vote_forced` contrast again on the
votes with mass 0.5 or more in both conditions. This was added after the 4B smoke games and before any 32B game.

Verdict (32B runs with the detective speaking, `vote_forced` the primary readout, `vote_notes` the secondary):

| Verdict | When |
|---|---|
| EXPERIENCE CLOSES THE GAP | `past` right in 90% of games or more, `past - plain` interval above 0 and `past - past_shuffled` interval above 0 |
| LABELS HELP, GAP STAYS | `past - past_shuffled` interval above 0, `past` below 90% |
| GAP HOLDS | `past - plain` interval includes 0 or is below it |
| TEXT, NOT LABELS | `past - plain` interval above 0 and `past - past_shuffled` interval includes 0 |

The paper (reader vs listener, review of 14 December) keeps the listener-side framing under the first three; under
TEXT, NOT LABELS, or if measure 1 shows no loss from the notes (forced right and real wrong no more often than the
reverse), the reader-vs-listener gap is not the paper's base, and the methodological pitfalls are.

## Commands

```
python experiments/25_vote_reads/donors.py --check                 # donors.json against the logs
penumbra-batch configs/vote_reads_4b.json                         # laptop, Qwen3-4B
penumbra-batch configs/vote_reads.json                            # A100, Qwen3-32B (experiments/13_pilot_32b/cloud.ipynb)
python experiments/25_vote_reads/analyse.py --log data/vote_reads/games.jsonl   # the measures and the verdict
```

## Not done

Nothing is played yet. The 4B run's donors are 32B games, not its own.
