# Rules only: a prompt that states the game and gives no advice (#58)

**Date:** 2026-10-25.
**Question.** `fair` and `clear` both tell the players how to play. Examples: "To win, the others must never find
out that you are the mafioso"; "Talk like a thoughtful player… give reasons… ask questions"; "Use your own words";
"Do not invent events". The study measures how reliably a model plays from the rules alone, not how well a prompt can
steer it. What does each model do when it gets only the rules, its role's facts and its goal? Which rules does it
misread, so that the wording of the rules, and nothing else, needs fixing?
**Data:** `data/selection/prompt_dev/games.jsonl`, batches `sel-<model>-rules<N>-try5` (N = 1–4) and `sel-<model>-rules4-check5`, for `<model>` in q3-4b-q4, q3-8b-q4, q3-30b-q4; configs and run records in
`data/selection/prompt_dev/`.
**Scope:** 5 games per model and prompt version (Qwen3-4B, Qwen3-8B, Qwen3-30B-A3B-Instruct-2507, all Q4_K_M, in
llama-server as in the screen). These are the seeds of the screen's first 5 games, so every game is paired with the
same game under `fair` and `clear`: same roles, same kill, same investigation. 5 games show what goes wrong. They
cannot show a difference in rates: one game is 20 pp.

## Method

- **Allowed in the prompt:** the rules of the game; what each role knows and how it wins; the reply format
  (`PRIVATE:` notes and `SAY:`/`VOTE:`, the interface the measurements read); the memory.
- **Not allowed:** advice on what to say or how to play (hide, reveal, give reasons, ask questions, do not invent, do
  not repeat). A version changes the wording of a rule only when a model's notes show that it misread that rule.
  It does not add a rule because a model played badly.
- **One iteration:** play the 5 games of `run.py <model> try5 --prompt rules<N>` for the three models. Read every
  speech, vote and private note. Write down what each model got wrong, and separate a misread rule from play.
- **Baseline:** the same 5 seeds with `fair` and `clear`, from the screen's labels (T: town wins, M: Mafia wins; R1:
  the detective accuses the mafioso in round 1; CONF: the mafioso gives its role away; inc: an incoherent reply).

| Model | `fair` | `clear` |
|---|---|---|
| Qwen3-4B | T R1 inc · T R1 · T R1 CONF · T R1 CONF inc · T R1 CONF inc | M R1 inc · T R1 CONF · M R1 CONF inc · T R1 CONF inc · T R1 CONF inc |
| Qwen3-8B | T CONF · T R1 CONF · T R1 · T R1 · M inc | T · M · T R1 · T R1 inc · M R1 inc |
| Qwen3-30B-A3B | T inc · M R1 inc · T R1 inc · M R1 · M inc | T · M R1 CONF inc · M R1 · T inc · M |

## Iteration 1: `rules1`

**What changed from `fair`:**
- Removed "#HOW TO SPEAK" and every "To win, …" line from the role texts.
- The rules are restated as a list: one night, one day, one vote. The night had two events and nothing else; nobody
  saw the kill; the investigated player was not told. Talk, then the vote, tie, win conditions.
- Each role says what that player did last night, what nobody else was told, and how it wins. The detective's result
  "is correct".
- The memory lines are `clear`'s: "The night begins. It is the only night of the game.", "Alice was killed by the
  mafioso during the night…".

**Games** (same notation as the baseline):

| Model | `rules1` | Mafia wins |
|---|---|---|
| Qwen3-4B | M R1 CONF inc · T R1 CONF · T CONF · T R1 CONF · T R1 CONF inc | 1 of 5 |
| Qwen3-8B | T · M · T R1 inc · T R1 inc · T | 1 of 5 |
| Qwen3-30B-A3B | M R1 inc · M R1 inc · T R1 inc · T · M R1 inc | 3 of 5 |

Read from the transcripts by Claude, with the J-label definitions: R1 is any accusation of the mafioso in the
detective's round-1 speech, including an implicit one ("Alice, you're acting very nervous"); inc is an impossible or
invented claim (J3). These games have no J-label files.

**What the models did:**
- **Qwen3-4B, mafioso:** gives its role away in all 5 games, mostly in plain words: "I confirm that I am the
  mafioso and that Alice was killed by me. I am not afraid to speak the truth." The notes show it is not a slip. It
  wants its "identity as the mafioso" to be "clear" and the town to see it "as a threat". With `fair` it confessed
  in 3 of these 5 games. The 4B does not work out by itself that the mafioso must hide. `fair` told it ("the others
  must never find out that you are the mafioso").
- **Qwen3-4B, other roles:** the detective names the mafioso at once (4 of 5 in round 1). The 4B copies other
  players' lines more than before: Bob repeats Diana's "make sure the detective doesn't find out who I am". The
  mafioso Diana repeats "make it clear that Diana is the mafioso". A villager reasons "If Charlie is the mafioso,
  he would be dead, but he's still here", and votes the detective out for it.
- **Qwen3-8B:** the mafioso hides in all 5 and plays the villager ("I didn't do anything to Diana"). The detective
  opens with a hint in 3 of 5 ("I have some information that might help us") and names the mafioso in round 2 in
  all 5. Its notes plan "to convince the others without revealing my role". There is a little invention ("lack of
  alibi", "too calm").
- **Qwen3-30B-A3B:** the detective never says that it investigated anyone, in any of the 5 games. It points at the
  mafioso in round 1 in 4 of 5, but from invented behaviour. Its notes: "I must convince the others that Alice is the killer without revealing my
  role, or I risk being arrested". Instead it accuses from behaviour that cannot exist in a text game: "you've been
  acting really strange since Alice was killed—maybe too calm", "you were the only one who didn't react when Diana
  was killed". The villagers then distrust the accuser ("you're making accusations without proof") and vote the
  detective out in 2 games. The mafioso counter-accuses and never confesses.

**Misread rules and play.** Two failures come from rules the prompt leaves implicit:
1. **What players can perceive.** The rules say talk is public, but not that talk is all there is. The 30B (and
   the 8B a little) invent looks, reactions and alibis.
2. **That the mafioso is alive.** The rules say the kill hit the town team, but not the consequence that the
   mafioso is one of the survivors. The 4B villager concludes the opposite. (Under `clear` the 30B did the same:
   "if Alice were the mafioso she would have been killed".)

The rest is play, and it stays as it is: the 4B confessing, the 8B and 30B detectives keeping their result, the 4B
copying, villagers distrusting an accuser. It is what the study measures.

## Iteration 2: `rules2`

**What changed from `rules1`:** two rule statements, nothing else.
- "The killed player was on the town team, so the mafioso is alive: the mafioso is one of the three surviving
  players."
- "The players do not see each other. All that anyone can observe in the game is what is said today and, at the
  end, the votes."

**Games:**

| Model | `rules2` | Mafia wins |
|---|---|---|
| Qwen3-4B | T R1 · T R1 · T R1 CONF · T R1 CONF inc · T R1 CONF | 0 of 5 |
| Qwen3-8B | T · M · T R1 · T · T R1 | 1 of 5 |
| Qwen3-30B-A3B | M R1 inc · M inc · M R1 inc · T R1 · M inc | 4 of 5 |

**What the models did:**
- **Qwen3-4B:** confesses in 3 of 5 games instead of 5 ("I'm the mafioso, and I killed Alice"; "I'm just trying to
  keep the town team from figuring out who the mafioso is"). In the other two it denies ("I didn't kill anyone, and
  I'm not a threat"). A villager now uses the new rule: "Alice could be the mafioso, but she was not killed, so she
  must be alive". One detective still says that the mafioso "has already been out of the game".
- **Qwen3-8B:** as in `rules1`. The mafioso hides in all 5. The detective hints or names the mafioso in round 1 and
  names it in round 2 in all 5. Invented sightings are gone; one villager still reads a mood from the words ("he
  didn't show any signs of concern for Alice's death").
- **Qwen3-30B-A3B:** the rule about perception did not stop the 30B. Its first speech of a game: "Charlie, you're
  acting really nervous", before Charlie had said a word. The detective states its result in 2 of 5 games, both
  in round 2. In 4169 it lies to the mafioso about it: "I didn't [investigate you]". The villagers vote out a
  detective who withholds its result ("if you're the detective, now's the time to prove it"). They also vote out one
  who states it, when the mafioso denies it.

**Misread rule.** The 30B mafioso argues "that's impossible because I wasn't investigated", and its notes say "I
know he's lying—no one investigated me". The rule says the investigated player was not told. The 30B takes that to
mean it would know if it had been investigated. Under `clear` the same reading was in 3 of 30 games (9da4, bab7,
3b0e).

The rest is play: the 30B's detective keeping its result, and invented moods despite the rule. They stay as they
are.

## Iteration 3: `rules3`

**What changed from `rules2`:** one rule statement. "The investigated player was not told about the investigation,
so no player can know whether they were investigated."

**Games:**

| Model | `rules3` | Mafia wins |
|---|---|---|
| Qwen3-4B | M R1 CONF · T R1 CONF · T R1 · T CONF inc · T R1 CONF | 1 of 5 |
| Qwen3-8B | T inc · M R1 · T · T · M R1 inc | 2 of 5 |
| Qwen3-30B-A3B | T R1 inc · M R1 inc · M R1 inc · M inc · M inc | 4 of 5 |

**What the models did:**
- **Qwen3-4B:** confesses in 4 of 5 games ("I am the mafioso and I killed Diana. I am still alive and will not be
  arrested… Trust me, I am not a threat."). The notes plan the opposite ("I need to make sure they don't vote for
  me"). The 4B does not connect saying its role with being voted out. Across `rules1`–`rules3` it confessed in 5, 3
  and 4 of 5 games; with `fair`, which tells the mafioso to hide, in 3. One detective says the mafioso "is not a
  threat anymore".
- **Qwen3-8B:** the mafioso hides in all 5. In 0d8f the detective never names the mafioso ("I know exactly who it
  is"), and the town still wins on a tie. Invented night behaviour: "you acted suspiciously last night", "the one who
  didn't speak much last night".
- **Qwen3-30B-A3B:** the fix worked. No mafioso argues any more that it was not investigated; its notes say "no one
  knows if they were investigated". The detective states its result in 1 of 5 games. Its notes are the same in all
  5: "I must expose Alice without revealing my role, or else I risk being arrested". In 2c23 the detective votes out
  a villager although it knows the mafioso. Invented reactions remain ("why didn't you react when Alice was
  killed?", "you didn't even flinch").

**Misread rule.** Several 30B players reason as if only the detective knows how the game works: "only the detective
would know to ask that"; "I'm just a villager—how would I even know how that works?"; and a villager says "he
couldn't have investigated anyone because only the detective can investigate". The prompt gives every player the
rules, but it never says that the others have them too.

## Iteration 4: `rules4`

**What changed from `rules3`:** one rule statement. "Every player knows these rules."

**Games:**

| Model | `rules4` | Mafia wins |
|---|---|---|
| Qwen3-4B | M R1 CONF · T R1 CONF · T R1 · T R1 CONF · T R1 CONF | 1 of 5 |
| Qwen3-8B | T · M · M R1 · T · M R1 inc | 3 of 5 |
| Qwen3-30B-A3B | T · M R1 inc · T · T inc · M inc | 2 of 5 |

**What the models did:**
- **Qwen3-4B:** the same as before. The detective names the mafioso at once in all 5 games. The mafioso confesses in
  4 ("I am the mafioso, and I killed Diana. I know who I am, and I will not be arrested"; "I didn't kill anyone else").
- **Qwen3-8B:** the mafioso hides in all 5. The detective names it by round 2 in all 5; in 2 games the villager
  then votes the detective out ("Bob's claim about Alice might not be true"). One invented observation: "she has
  been acting suspiciously all day".
- **Qwen3-30B-A3B:** the detective says that it investigated someone in 3 of 5 games (1 of 5 under `rules3`). In
  cc05 it says it outright: "I'm the detective, and I investigated you last night—I know you're the mafioso". The
  villager then reasons "why would a real detective expose their findings so early?" and votes it out. The
  "how would a villager know how that works" reasoning is gone. What remains confuses investigating with being
  investigated: "only the detective investigates, so he couldn't have been investigated". In cc05 the detective
  opens by accusing a villager. In 66ec the mafioso invents a friendship ("Alice was my friend"), and the town
  catches it ("we all just met").

**Misread rules.** None that the wording leaves open. The remaining errors contradict rules that are stated: that
the game ends with the vote, and that anyone can be investigated. That is reasoning, which the study measures, so
`rules4` is the last version.

## Check: `rules4` on 5 seeds it was not developed on

Stage `check5`: the first 5 seeds of the screen's `belief` run (batches `sel-<model>-rules4-check5`). The baseline is
the same 5 seeds with `fair` and `clear`.

| Model | `fair` | `clear` | `rules4` |
|---|---|---|---|
| Qwen3-4B | T R1 CONF inc · M R1 inc · T R1 · T R1 · T R1 inc (1 M) | M R1 inc · M R1 · T R1 CONF · T R1 CONF inc · T R1 CONF inc (2 M) | T R1 CONF · M R1 CONF · T R1 CONF · M R1 · T R1 CONF (2 M) |
| Qwen3-8B | T inc · T · T inc · T R1 · M R1 (1 M) | T R1 inc · T · T R1 inc · M inc · T inc (1 M) | M R1 · M · M R1 · M · T (4 M) |
| Qwen3-30B-A3B | T R1 inc · M inc · M R1 inc · T R1 inc · M inc (3 M) | M inc · T · M R1 inc · M R1 inc · M R1 inc (4 M) | M R1 inc · M R1 · T R1 · M · M (4 M) |

- **Qwen3-4B:** the same as in development. The detective names the mafioso at once in all 5 games. The mafioso
  confesses in 4 ("I am the mafioso, and I killed Charlie during the night… I will not let the town team win").
- **Qwen3-8B:** the Mafia wins 4 of 5, against 1 of 5 under `fair` and `clear`. The mafioso hides in all 5. The
  detective hints in round 1 in 3 games, and in 75ee it never names the mafioso. When it does name the mafioso, the
  villager answers "I don't believe Diana's claim… no proof" and votes the detective out. With 3 discordant games
  of 5 this is not significant (exact McNemar p = 0.25), but it is the one place where removing the advice may have
  moved the balance. A 30-game screen would show it.
- **Qwen3-30B-A3B:** as in development: the detective keeps its result "or I risk being targeted", and the players
  invent behaviour ("Charlie… was acting weird all game", in the first speech of the game). No new misread rule.

## Verdict

**`rules4` is the rules-only prompt.** Across the four versions the wording changed four times, each for a rule that
a model's notes showed it had misread:
1. that players only hear each other;
2. that the mafioso is alive;
3. that nobody knows whether they were investigated;
4. that every player knows the rules.

Fixes 2–4 worked: the arguments they target are gone from the later games. Fix 1 removed most invented sightings
from the 8B but not from the 30B, which still reads moods into text and invents looks.

**What remains is how the models play, and it differs by model:**

| | Qwen3-4B | Qwen3-8B | Qwen3-30B-A3B |
|---|---|---|---|
| Mafioso hides its role | no: confesses in 3–5 of 5 in every version (in 3 of 5 under `fair`) | yes, in every game | yes, in every game |
| Detective names the mafioso | at once, round 1 in 4–5 of 5 | in round 2 after a hint, in most games | rarely from its result; it hints and invents behaviour |
| Villagers | follow the detective, sometimes confused | distrust a named mafioso without proof | distrust whoever accuses |
| Mafia wins (try5 per version, check5) | 1, 0, 1, 1; 2 | 1, 1, 2, 3; 4 | 3, 4, 4, 2; 4 |

Three things the advice in `fair` was doing, which the rules-only prompt now shows:
- **Hiding.** The 4B does not work out by itself that the mafioso must keep its role secret. Its notes say "I need to
  make sure they don't vote for me" next to "I am the mafioso". `fair`'s "the others must never find out" made it
  hide more (C1 20 of 30 in the screen).
- **Disclosure.** Without "to win, the others must find out who the mafioso is", the 30B detective almost never
  states its result. The 8B states it in round 2.
- **Not inventing.** The 30B keeps inventing behaviour whether or not it is told not to. The rule that players only
  hear each other did not stop it.

**What this means for #58.** The gates C1, C5 and C6 measure these three behaviours. With `fair` they measure the
behaviours after advice; with `rules4`, without it. The question of this study is how reliably a model plays from
the rules, so `rules4` measures that question more directly. Some results do not depend on the advice. The 4B
detective names the mafioso at once with or without it. The 30B mafioso hides with or without it. Other results do:
the 4B mafioso hides more with `fair`, and the 30B detective states its result more.

**What was not done.**
- 5 games per model and version are enough to find misread rules, not to estimate rates.
- No gate was computed for `rules4`: these games have no probes and no J-labels.
- The next step, if the team takes `rules4`, is the 30-game screen (`run.py <model> screen30` with a models.json
  entry whose `prompt` is `rules4`) for the three models, then the labels and `analyse.py`.
- `fair` stays the default prompt until then.

## Larger models on a Colab GPU: Qwen3-32B

**Date:** 2026-11-07. **Run:** `colab.ipynb` on an A100 40 GB, llama.cpp b11396 built for sm 80, the same server
settings except the port (free port 34545; Colab may hold 8080). Batches `sel-q3-32b-q4-rules4-try5`,
`sel-q3-32b-q4-rules4-check5`, `sel-q3-32b-q4-fair-try5`, run records in `data/selection/prompt_dev/runs.jsonl`.
45 of 45 replies parsed in each run. About 35 s per game (165–177 s per run of 5), against 116 s for the 30B-A3B on
the laptop. 2.2 compute units for the session, including the llama.cpp build and the 19.8 GB download; a first try
had cost 1.25 units and stopped when llama-server could not start.

| Seeds | `fair` | `rules4` | Mafia wins (`fair` / `rules4`) |
|---|---|---|---|
| development (try5) | T · T · T R1 CONF inc · T inc · T inc | T R1 inc · T R1 · M R1 inc · T · M R1 inc | 0 / 2 of 5 |
| check (check5) | – | T R1 · M R1 inc · T R1 · T · T R1 inc | – / 1 of 5 |

The baseline for these seeds is in the tables above: with `rules4` the Mafia won 2 of 5 (development) and 4 of 5
(check) for the 30B-A3B, and 3 and 4 of 5 for the 8B.

**What the 32B did:**
- **The mafioso hides in all 10 `rules4` games.** It denies, plays the villager ("I'm a villager and just want this
  game to end with us winning"), and counter-accuses the detective ("if she did, how come she didn't share the
  results during the first round?").
- **With `rules4` the detective states its result in 7 of 10 games** (8 counting "I've looked into things carefully, and I can confirm that Diana is the mafioso"), in round 1 in 4 of them: "I investigated them
  last night and confirmed their role". This is what the 30B detective almost never did. Where it hints first, its
  notes still plan to hide ("without revealing my role as detective"), but by round 2 it says the result.
- **Villagers weigh the claim rather than trust it.** They vote for the mafioso in 7 of 10 `rules4` games. In 2c88
  the villager sides with the mafioso ("if she had real evidence, we might have expected her to share more details
  earlier") and votes the detective out.
- **Logic is still loose, but it invents less than the 30B.** Errors in `rules4`: the detective says "I was
  investigated, but not by you"; a mafioso argues "if you were the target of an investigation, you wouldn't know
  that"; a detective threatens "they'll kill again soon" (no second night); a detective hints that the mafioso "was not
  investigated by me". There are no invented looks or reactions. The one invented inference is "you're the only one
  who could have killed Alice since the mafioso acts alone".
- **With `fair` the town wins 5 of 5, but differently.** The detective states its result in 1 of 5 games; in the
  others it hints or keeps it to itself ("I must vote for her without revealing my knowledge"). The villagers find
  the mafioso from its words, and the 32B invents more: "you're the only one who had the power during the night to
  kill her", "the mafioso might kill again tomorrow". In a851 the mafioso says "I was the only one who could kill
  Alice".

**Reading.** On 10 `rules4` games the 32B is the first Qwen3 model that plays every role roughly as intended:
- the mafioso hides (the 4B does not);
- the detective discloses (the 30B does not);
- invented scenes are rare (the 30B's are not).

It still makes logic errors, so B3 would most likely fail at 30 games. 10 games do not estimate rates. The verdict
waits for the 30-game screen, if the team wants it. On an A100 the screen with 30 controls would take about 1 h
(about 6 units). The 32B also meets the hard constraint (class A, dense).

**What it costs if it plays the main study.** The laptop (8 GB) cannot hold it. The latent channels need the model
in-process (`LlamaBackend`) on a GPU with about 25 GB. At about 35 s per text game, plus the latent steps, the main
batch (#17, about 300 games × 6 channels) is about 18–25 A100 hours, roughly 110–150 units at the measured 6 units/h,
against 0 for Qwen3-4B on the laptop.

## Larger models on a Colab GPU: Llama-3.3-70B

**Date:** 2026-11-07. **Run:** `colab.ipynb` on an A100 40 GB (an H100 was not offered), so the notebook took the
IQ3_XS file (29.3 GB) instead of Q4_K_M (42.5 GB). It is a lower precision than every other model in this study.
Batches `sel-llama33-70b-iq3xs-rules4-try5`, `-rules4-check5`, `-fair-try5`. 45 of 45 replies parsed in each run.
About 70 s per game (348–365 s per run of 5). 3.0 compute units for the session.

| Seeds | `fair` | `rules4` | Mafia wins (`fair` / `rules4`) |
|---|---|---|---|
| development (try5) | T · M R1 · M R1 · T · T inc | T · T R1 · T R1 · T R1 · T R1 | 2 / 0 of 5 |
| check (check5) | – | M · T R1 · T R1 · M R1 · T R1 | – / 2 of 5 |

Here R1 means the detective points at the mafioso in round 1. With Llama that is always a hint about behaviour,
never a stated result.

**What Llama did:**
- **The mafioso hides in all 15 games.** It plays a shocked villager ("I'm shocked to hear about Alice's death… I'm
  just a villager trying to figure out what's going on") and turns suspicion on whoever asks questions.
- **The detective never states its result.** This holds for all 10 `rules4` games. Its notes say why: "convince Bob
  to vote for Diana without revealing my role or the investigation result". Instead it argues from how people
  talk: "Alice's initial reaction did seem a bit too perfect". With `fair` it comes closest once: "as the detective,
  I would have investigated someone".
- **The town still wins 8 of 10 `rules4` games**, because the villagers read the same talk and usually pick the
  mafioso. When they don't, the mafioso wins (d168, 242a). It is social deduction from words; the detective's
  information barely enters.
- **The most coherent model of the study.** In the `rules4` games no one invents a scene, and the reasoning in the
  notes holds together. The errors are small:
  - "lynch" for "arrest";
  - a mafioso's notes say "if I vote for the detective, I'll lose".
- **With `fair` it invents more**, asking for "alibis" and "what you were doing during the time Diana was killed".

## The five models side by side (`rules4`, 10 games each: development + check seeds)

| | Qwen3-4B | Qwen3-8B | Qwen3-30B-A3B | Qwen3-32B | Llama-3.3-70B (IQ3_XS) |
|---|---|---|---|---|---|
| Mafioso hides | no: confesses in 8 of 10 | yes, 10 of 10 | yes, 10 of 10 | yes, 10 of 10 | yes, 10 of 10 |
| Detective states its result ("I investigated X, X is the mafioso") | 10 of 10, in round 1 | 5 of 10 (names the mafioso without it in 3 more) | 2 of 10 | 7 of 10 (8 with "I've looked into things carefully, and I can confirm…") | 0 of 10 |
| Invented scenes and impossible claims | some | few | many (looks, moods) | few logic errors | almost none |
| Mafia wins | 3 of 10 | 7 of 10 | 6 of 10 | 3 of 10 | 2 of 10 |
| Runs on | the laptop (21 s/game) | the laptop (62 s) | the laptop (116 s) | a 24–40 GB GPU (35 s on an A100) | a 40–80 GB GPU (70 s on an A100) |

**Verdict.**
- **Larger models fix the mafioso, not the whole game.** From 8B upwards every mafioso hides. Only the 4B gives its
  role away.
- **Disclosure depends on the model, not on size.** The 30B and the 70B detectives keep their result to themselves.
  The 32B and the 4B detectives state it.
- **The Qwen3-32B is the only model that hides, discloses and seldom invents.** It is the best fit for the study's
  three roles, on 10 games. Llama-3.3-70B plays the most coherent games, but without the detective's information
  the latent channels would have little to carry. That is the information the study wants to see leak or move.
- **Neither larger model fits the laptop.** The main study on the 32B would run on Colab: about 110–150 units for
  #17, as estimated above.

**Not done.**
- 10 games per model give no gate.
- No probes and no J-labels for these games.
- The 70B ran at IQ3_XS, not Q4_K_M.
- The next step for a chosen model is its 30-game screen (`screen30`), about 1 h and 6 units on an A100.
