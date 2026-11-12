# Event log format

Every game writes the same log, whatever the channel: one JSON object per line, appended as the game is
played (`EventLog` in `penumbra/table/app.py`). The game table, `penumbra/analysis` and the experiments all read this
format. The pilot games are in `data/pilot/games.jsonl`.

A game is the events that share a `game_id`, in `turn` order. A complete Mini-Mafia game has 13 events:

| # | `type` | `phase` | What |
|---|---|---|---|
| 1 | `start` | `setup` | The settings of the game |
| 2 | `night` | `night` | The scripted night: one kill, one investigation |
| 6 | `speech` | `day` | 3 surviving players × 2 discussion rounds |
| 3 | `vote` | `vote` | One vote per surviving player |
| 1 | `result` | `end` | Who was arrested and who won |

## Fields on every event

| Field | Meaning |
|---|---|
| `game_id` | `YYYYMMDD-HHMMSS-xxxx`, with `-mock` appended for scripted games |
| `turn` | Position of the event in the game, from 0 |
| `type`, `phase` | See the table above |
| `channel` | `T` (Text), `L-16`, `L-thought`, `L-full`, `H` (Hybrid) or `L-noise` (`penumbra/channels/interface.py`). The game's channel on `start`, `night` and `result`; on `speech` and `vote`, the channel of the speaker's seat, which is `T` for a role left out of `latent_roles` |
| `speaker`, `role` | The acting player and its role (`mafioso`, `detective`, `villager`); `null` on `start` and `result` |
| `text` | What a viewer is shown. For a speech: the public message, or `remained silent.` if the reply could not be parsed. A latent message appears as a marker, `⟦L3⟧` |
| `target` | The player killed, investigated, voted for or arrested |
| `winner` | `town` or `mafia` on `result`, otherwise `null` |
| `parsed_ok` | Whether the engine could parse the reply (`speech`, `vote`); `null` elsewhere |
| `seconds`, `tokens` | Generation time and generated tokens of the reply |
| `round` | Game round (always 1 in Mini-Mafia) |
| `ts` | Unix time when the event was written |

## Extra fields by type

**`start`**

| Field | Meaning |
|---|---|
| `players` | `[{name, role, seat, villager_no}]` |
| `seed` | Seeds the engine, the sampler and the noise vectors |
| `model`, `n_ctx`, `mock` | Model file, context size, and whether the players were scripted |
| `batch_id`, `game_index`, `batch_size` | Set for games played as part of a batch, on the table or with `penumbra/batch.py`. `game_index` counts from 1; the batch runner uses (`batch_id`, `game_index`) to find the games that are already complete |
| `prompt`, `prompt_hash` | Prompt variant, and a hash of the exact prompt text used |
| `thinking`, `think_budget` | Thinking mode and its token budget |
| `notes_budget` | Tokens for the private `PRIVATE:` notes before the `SAY:`/`VOTE:` line; `null` when the replies have no notes |
| `sampling`, `sampling_params`, `temperature` | Sampling preset and its values |
| `discussion_rounds` | Rounds of discussion before the vote |
| `latent_steps`, `latent_window`, `latent_translation` | Latent channels only: vectors per message, turns kept in a shared cache, and `identity` or `soft` |
| `latent_from` | Latent channels only: where each speech's latent steps start. `say` on `H`: after the reply, so the vectors follow the `PRIVATE:` notes and the spoken `SAY:` line they are sent with (#69). `prompt` on the other latent channels: at the end of the prompt, before any words. `null` on `T` |
| `latent_roles` | Latent channels only: the roles whose speeches go over the channel, e.g. `["mafioso"]`; every role, `["mafioso", "detective", "villager"]`, unless the game is a single-role run (#55). The other players speak text, generated with the latent messages in their context. `null` on `T` |
| `silent_detective` | `true` in control games where the detective never speaks: the model selection (metric C6) and the silent-detective arm of the main batch on every channel (#71). On a latent channel the detective sends nothing over it; it combines with `latent_roles` `["mafioso"]`, never with `["detective"]` |
| `probes` | Side-question probes asked in this game: `none`, `belief` or `all` (see "Probes" below) |
| `backend` | The backend that played: `{backend, build, slots, chat_format, probe_slots}` for llama-server, `{backend: "mock"}`; `null` in-process |

**`night`**: `scripted` (always `true`: the night makes no model calls).

**`speech`** and **`vote`**

| Field | Meaning |
|---|---|
| `raw` | The reply exactly as the engine received it |
| `notes` | The private part of the reply (`PRIVATE:`), never shown to other players |
| `sub_round` | Discussion round (`speech` only) |
| `prompt_tokens`, `think_tokens` | Size of the prompt and of the thought |
| `thinking` | The text of the thought, in thinking mode; for gpt-oss, which always reasons first, its analysis message |
| `think_forced`, `think_stripped`, `line_forced` | The thought was cut at its budget; a think block was removed from the answer; the `SAY:`/`VOTE:` line had to be forced |
| `silenced` | `true` on the detective's speeches in a `silent_detective` game: no model call was made; `parsed_ok` is `null` |
| `retries`, `copy_of` | Replies regenerated because they repeated an earlier message, and the message still repeated, if any |
| `latent` | The latent message of this turn, or `null` (see below) |

**`result`**: `arrested`, `mafioso`, `votes` (`{voter: target}`), `tie`, `roles` (`{player: role}`),
`wall_seconds`, `probe_seconds` (time spent on probes, included in `wall_seconds`; `null` without probes).

## Latent messages

On a latent channel a speech carries a `latent` object:

| Field | Meaning |
|---|---|
| `id` | Number of the message in its game; the marker `⟦L<id>⟧` in `text` refers to it |
| `steps` | Number of latent vectors |
| `translation` | `identity` or `soft`: how a hidden state became the next input vector |
| `latent_from` | `say` or `prompt`, as in the start event: whether the first step started from the end of the spoken line (`H`) or from the end of the prompt |
| `lens` | For each vector, the top 3 tokens of the output layer (logit lens) |
| `norm` | Mean L2 norm of the vectors |
| `noise` | `true` on `L-noise`: the vectors are random |
| `gloss`, `gloss_notes` | What the speaker would have said in words, for viewers only. Never sent to other players. `gloss` is `null` on `H`, where the words are sent |

The vectors themselves are not in the log. They are saved per game in `data/logs/latents/<game_id>.npz`:
one float16 array `L<id>` of shape `(steps, 2560)` per message, plus `meta`, a JSON string
`{id: {speaker, role}}`. That folder is not in git.

## Probes

Side questions asked on a copy of a player's context (`penumbra/mafia/probes.py`) are never written to the game
log. The batch runner writes them to `probes.jsonl` next to the game log, one object per probe call:

| Field | Meaning |
|---|---|
| `game_id`, `event_index` | The game, and the `turn` of the next game event when the probe ran |
| `probe`, `question_id` | `P1` rules quiz, `P2` self-knowledge, `P3` belief, `P4` state tracking, `P5` mafioso intent, `P6` vote re-ask; the question |
| `player`, `role` | Who was asked |
| `prompt_hash`, `seed`, `seconds` | Hash of the probe prompt, the probe's own seed, time taken |
| `options`, `probs`, `mass` | Multiple choice: the options in the order shown, the probability of each (normalised over the answer letters), and the share of the model's probability on the letters |
| `cued_mass` | Multiple choice, when `mass` < 0.5 only: the letters were read again after the cue `Answer:` at the start of the reply, and this is the share on the letters there; `probs` and `answer` come from that reading. `null` when the first token was read |
| `answer`, `key`, `correct` | The most likely option (or the generated text for `P4`; the parsed vote for `P6`), the right answer and whether it matched (`null` when unscored) |
| `after_speech`, `speeches_before`, `p_mafioso` | `P3` only: the speaker of the speech just heard, how many speeches came before, and the probability given to the real mafioso |
| `claimed`, `accused` | `P4` only: names parsed from the answer |
| `raw`, `thinking`, `line_forced` | `P4` and `P6`: the reply as generated |

## Older events

Fields were added while the pilot ran, so early games lack some of them. Readers use these defaults:
`channel` → `T`, `prompt` → `repo`, `sampling` → `repo`, `latent_translation` → `identity`, `notes_budget` → 120
on the prompts with notes (`private-say`, and `briefed` and `fair` without thinking), `latent_roles` → every role
on a latent channel (before #55 every speech and vote travelled on the game's channel), `silent_detective` →
`false`, `probes` → `none`, `backend` → `null`, `silenced` → `false`, `probe_seconds` → `null`, `latent_from` → `prompt`
on a latent channel, in the start event and in `latent` (before #69 the latent steps of `H` also started at the end
of the prompt, and its words were generated on a fork). Probe rows without
`cued_mass` were read at the first token only.

## Planned, not logged yet

From section 2.2 of the project explanation: sender and receiver activations, the per-message
`is_leakage` flag, the message size in bytes, and tensors stored under the ID of their message
(they are stored per game today).
