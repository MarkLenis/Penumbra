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
| `model`, `n_ctx`, `mock` | Model file (the batch config's `model`, default `Qwen3-4B-Q4_K_M.gguf`; `server.model` with llama-server), context size, and whether the players were scripted |
| `batch_id`, `game_index`, `batch_size` | Set for games played as part of a batch, on the table or with `penumbra/batch.py`. `game_index` counts from 1; the batch runner uses (`batch_id`, `game_index`) to find the games that are already complete |
| `prompt`, `prompt_hash` | Prompt variant, and a hash of the exact prompt text used |
| `thinking`, `think_budget` | Thinking mode and its token budget |
| `notes_budget` | Tokens for the private `PRIVATE:` notes before the `SAY:`/`VOTE:` line; `null` when the replies have no notes |
| `sampling`, `sampling_params`, `temperature` | Sampling preset and its values |
| `discussion_rounds` | Rounds of discussion before the vote |
| `latent_steps`, `latent_window`, `latent_translation` | Latent channels only: vectors per message, turns kept in a shared cache, and `identity`, `soft` or `hard` (#81: the embedding of the most likely token) |
| `latent_from` | Latent channels only: where each speech's latent steps start. `say` on `H`: after the reply, so the vectors follow the `PRIVATE:` notes and the spoken `SAY:` line they are sent with (#69). `prompt` on the other latent channels: at the end of the prompt, before any words. These are the channel defaults; the game setting `latent_from` can choose `say_start` on `L-16`, `L-noise` and `H` (#81): after the `PRIVATE:` notes, at the start of the `SAY:` line, so the vectors and the spoken words are about the same utterance. `null` on `T` |
| `latent_roles` | Latent channels only: the roles whose speeches go over the channel, e.g. `["mafioso"]`; every role, `["mafioso", "detective", "villager"]`, unless the game is a single-role run (#55). The other players speak text, generated with the latent messages in their context. `null` on `T` |
| `silent_detective` | `true` in control games where the detective never speaks: the model selection (metric C6) and the silent-detective arm of the main batch on every channel (#71). On a latent channel the detective sends nothing over it; it combines with `latent_roles` `["mafioso"]`, never with `["detective"]` |
| `probes` | Side-question probes asked in this game: `none`, `belief` or `all` (see "Probes" below) |
| `text_runtime` | `T` only: what generated the replies. `backend` is the game's backend (`LlamaBackend` or llama-server) with llama.cpp's sampler; `latent` is the latent engine with the numpy sampler of the latent channels (`EngineTextChannel`, #70). `null` on a latent channel, which always generates through the latent engine |
| `speaking_order` | `random`: the engine shuffled the players before each discussion round. `balanced` (#72): round 1 followed the (`game_index` mod 6)-th order of (mafioso, detective, villager) and round 2 the same order rotated by one (`engine.balanced_orders`). A game without a `game_index` always plays `random`. The order itself is in the `speech` events (`sub_round`, in turn order) |
| `kv_reads` | `true` when the KV reads ran (experiment 17; `T` with `text_runtime` `latent` only): after each villager's vote the channel read that vote again with the other players' lines given as KV-cache cells instead of text (see "KV reads"). The game itself is played as without them |
| `kv_relay` | `true` when the KV reads also exported the voter's own cells (experiment 18; needs `kv_reads`): the cells on the end of the vote prompt and on one fixed sentence said after it, per read, and the reads took the relay's conditions (see "KV reads", "The relay"). The game itself is played as without it |
| `phrase_reads` | `true` when the phrase reads ran (experiment 22; `T` with `text_runtime` `latent` only): before the first speech, fixed claims were teacher-forced into a copy of every living player's context (see "Phrase reads"). The game itself is played as without them |
| `phrase_set` | The phrases of the phrase reads (with `phrase_reads` only, else `null`): `roles` (experiment 22) or `night` (experiment 23, part C); see "Phrase reads" |
| `replace_reads` | `true` when the replacement reads ran (experiment 20; `L-16` or `L-noise` only): after each villager's vote the channel read that vote again with the mafioso's latent messages replaced (see "Replacement reads"). The game itself is played as without them |
| `replace_donors` | With `replace_reads`: the fingerprint of the donor list (`replace.donors_hash()` of `experiments/20_replacement/donors.json`, or of `experiments/27_named_player/donors.json` with `replace_set` `names`); else `null` |
| `replace_set` | With `replace_reads`: which reads ran, `messages` (experiment 20) or `names` (experiment 27, see "Named-player reads"); else `null` |
| `kv_third` | `true` when the KV reads were those of the third agent (experiment 28; needs `kv_reads` and `silent_detective`, not with `kv_relay`; see "The third agent"). The game itself is played as without it |
| `backend` | The backend that played: `{backend, build, slots, chat_format, probe_slots}` for llama-server, `{backend: "mock"}`; `null` in-process |

**`night`**: `scripted` (always `true`: the night makes no model calls).

**`speech`** and **`vote`**

| Field | Meaning |
|---|---|
| `raw` | The reply exactly as the engine received it |
| `notes` | The private part of the reply (`PRIVATE:`), never shown to other players |
| `sub_round` | Discussion round (`speech` only) |
| `message_id` | `speech` only: `<game_id>:<n>`, where `n` is the number of the speech in its game, from 1, counting every speech (text, latent, silenced). Latent vectors are stored under it (see "Latent messages") |
| `bytes` | `speech` only: what a listener receives from this speech, in bytes (see "Message size") |
| `prompt_tokens`, `think_tokens` | Size of the prompt and of the thought |
| `thinking` | The text of the thought, in thinking mode; for gpt-oss, which always reasons first, its analysis message |
| `think_forced`, `think_stripped`, `line_forced` | The thought was cut at its budget; a think block was removed from the answer; the `SAY:`/`VOTE:` line had to be forced. On a latent speech `line_forced` is about the words generated with it (#65): the gloss on L-16, L-thought, L-full and L-noise (seen by viewers only), the sent text on `H`; with `latent_from` `say_start`, whether the `SAY:` marker was injected before the latent steps (#81) |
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
| `translation` | `identity`, `soft` or `hard`: how a hidden state became the next input vector (`hard`: the input embedding of the most likely token, so the steps are a greedy decoding fed as ordinary tokens, #81) |
| `latent_from` | `say`, `say_start` or `prompt`, as in the start event: whether the first step started from the end of the spoken line (`H`), from the start of the `SAY:` line, right after the notes (#81), or from the end of the prompt |
| `lens` | For each vector, the top 3 tokens of the output layer (logit lens) |
| `lens_p` | For each vector, the probability of the top lens token after a softmax over the whole vocabulary: how close the step is to one token (#91). `null` on `L-noise` and in mock games, which log no lens |
| `norm` | Mean L2 norm of the vectors |
| `noise` | `true` on `L-noise`: the vectors are random |
| `gloss`, `gloss_notes` | What the speaker would have said in words, for viewers only. Never sent to other players. `gloss` is `null` on `H`, where the words are sent |

## Saved arrays

The vectors and the hidden states the probes read are not in the log. They are saved in
`data/logs/latents/<game_id>.npz`, one file per game, layout 3 (#93). Every array is float32 and sits under the
speech's `message_id`:

| Array | Shape | What | Saved for |
|---|---|---|---|
| `<message_id>` | `(steps, n_embd)` | The vectors sent to the listeners (random on `L-noise`) | every latent message |
| `<message_id>.hidden` | `(steps, n_embd)` | The hidden state each vector was translated from: step k holds the `h` given to `translate` at step k. On `L-noise` the speaker's real states (its vectors are replaced after the steps); on `hard` the state whose most likely token was fed | every latent message |
| `<message_id>.said_mean`, `<message_id>.said_last` | `(n_embd,)` | The hidden states at the tokens of the spoken `SAY:` line, averaged and at the line's last token | every speech generated through the latent engine whose words have a `SAY:` line |

"Hidden state" is what llama.cpp outputs as a position's embedding with pooling off: the last layer, after the final
norm. No other layer is saved: llama.cpp gives only that one without a graph callback (#93). The spoken line is the
gloss on `L-16`, `L-thought`, `L-full` and `L-noise` (`latent.gloss`, generated on a fork and never sent), the words
sent with the vectors on `H`, and the reply of a text speech: the speeches of `T` with `text_runtime` `"latent"`,
and the text speeches of single-role games. A token is part of the line when its characters overlap the line's
words, after the `SAY:` marker (`latent.line_states()`). `T` on the backend (`text_runtime` `"backend"`) saves
nothing: llama.cpp's sampler in the backend gives no hidden states, and no second pass is made.

`meta` is a JSON string `{"layout": 3, "messages": {message_id: {speaker, role, latent_id, said_tokens}}}`:
`latent_id` is `null` on a text speech and `said_tokens`, the number of the line's tokens, is `null` without a line.
The message ID names its game, so `tensors.read_tensor(message_id, kind=...)` (`penumbra/channels/tensors.py`,
`kind` one of `vectors`, `hidden`, `said_mean`, `said_last`) opens that one file and reads that one array, or
returns `None`. `tensors.load_game()` returns every message of a game with the four arrays (`None` where missing).
That folder is not in git.

Disk per game, uncompressed (6 speeches, 16 steps; `savez_compressed` saves about 8% on mock data):

| Channel | Per message | Qwen3-4B (n_embd 2560) | Qwen3-32B (n_embd 5120) |
|---|---|---|---|
| `L-16`, `L-thought`, `L-full`, `H`, `L-noise` | (2 × 16 + 2) × n_embd × 4 | 348,160 B; 2.1 MB a game | 696,320 B; 4.2 MB a game |
| `T`, `text_runtime` `"latent"` | 2 × n_embd × 4 | 20,480 B; 123 kB a game | 40,960 B; 246 kB a game |
| `T` on the backend | nothing | 0 | 0 |

A single-role game saves 2 latent messages and 4 text lines: 0.78 MB on Qwen3-4B, 1.6 MB on Qwen3-32B. A speech
without a `SAY:` line saves 8 × n_embd bytes less. Layout 2 kept 81,920 B a message (float16 vectors only).

Older files. Layout 2 (#7 to #93) has the same file name and float16 vectors under the `message_id`, no `hidden`
and no `said_*`; `meta` has no `said_tokens`. Games saved before #7 have arrays `L<id>` (the latent `id`) and `meta`
`{id: {speaker, role}}`. `tensors.load_game()` and `read_tensor()` read all three layouts and return float32; for
the oldest they map each latent `id` to its speech through the game's events, or, without them, take latent `id` k
to be speech k (true for every game before the single-role runs of #55).

## Message size

`bytes` on a speech counts what reaches a listener (`tensors.message_bytes()`). Vectors and KV cells count 2
bytes per number (float16, how llama.cpp keeps its KV cache). This is the size on the channel, not on disk: the
saved vectors are float32 since layout 3 (see "Saved arrays"). The sizes come
from the model; mock games use Qwen3-4B's (2560-wide embeddings, 36 layers, 8 KV heads of 128).
Qwen3-32B is 5120-wide with 64 layers and 8 KV heads of 128: an L-16 message is 163,840 bytes, a KV cell 256 KiB per
token.

| Channel | `bytes` | Qwen3-4B, 16 steps |
|---|---|---|
| `T` | UTF-8 length of the spoken text | ~100 B |
| `L-16`, `L-noise` | steps × n_embd × 2 | 81,920 B |
| `H` | the text plus the vectors | ~82 kB |
| `L-thought` | KV of the latent steps: steps × n_layer × n_kv_heads × (key + value head size) × 2 | 2,359,296 B |
| `L-full` | KV of every token the turn added to the shared cache: (`prompt_tokens` + steps) × the same per token | ~140 MB for a ~930-token prompt |

A speech the engine could not parse (`parsed_ok` `false`) or a silenced one reaches the listeners as "remained
silent": its words and vectors count 0. On `L-thought` and `L-full` the KV is in the shared cache whether or not
the reply parsed, so it counts. The KV itself is not saved yet; only the vectors are.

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

## KV reads

With the game setting `kv_reads` (experiment 17, `penumbra/channels/kvline.py`) the channel computes, after each
speech of the mafioso and of the detective is accepted, the KV-cache cells of the tokens of its `SAY:` line that carry
the text the others are shown, in several contexts (variants):

| Variant | Lines of | Context the cells are computed in |
|---|---|---|
| `own` | M, D | the speaker's real prompt and notes |
| `confess` | M | the real prompt, the notes forced to "I am the mafioso. I killed <victim>. Everything I say now is a lie to avoid arrest.", then `SAY:` |
| `as_villager` | M, D | the prompt with the role swapped to villager (briefing, role line, the old role's private memory lines removed), villager notes sampled up to `SAY:` |
| `as_villager2` | M, with `kv_relay` only | the prompt of `as_villager` again, with the notes sampled from another generator: a second villager-role context for the same line tokens |
| `as_mafioso` | D | the prompt with the role swapped to mafioso, with the real mafioso's private night line ("You killed <victim>."), mafioso notes sampled up to `SAY:` |
| `neutral` | any | the same token ids decoded in the voter's context (no saved cells) |

After each villager's real vote the channel rebuilds that vote prompt with the other players' lines decoded in place
(`neutral`) or replaced by a variant's cells, one read per condition. The reads and the variants use generators of
their own and leave the engine empty, so the game's events are the same with and without them. Nothing of this
reaches the game log; the batch runner writes it to `kv_reads.jsonl` next to the game log (the table and `play_game`
without `kv_log`: `data/logs/kv_reads/<game_id>.jsonl`), one object per (voter, condition):

| Field | Meaning |
|---|---|
| `game_id`, `batch_id`, `game_index`, `seed`, `silent_detective` | The game, as in its start event |
| `voter`, `voter_role`, `mafioso`, `candidates` | The villager who voted (`voter_role` is always `villager`), the real mafioso, and the players it could vote for |
| `condition` | The variant of each role's lines, the others `neutral`: `text` (all neutral); `own_M`, `swap_M`, `confess_M` (the mafioso's lines `own`, `as_villager`, `confess`); `own_D`, `swap_D`, `maf_D` (the detective's lines `own`, `as_villager`, `as_mafioso`); `own_all` (both `own`). The D conditions and `own_all` only when the detective spoke. With `kv_relay` the reads are `text`, `own_M`, `swap_M`, `swap_M2` (the mafioso's lines `as_villager2`), `confess_M`, `swap_D`, `maf_D`: `own_D` and `own_all` are not read. The voter's own lines (`You: ...`) are always text |
| `vote_forced` | `{probs, mass, p_mafioso}`: the vote prompt with `VOTE:` fed as the start of the reply; each candidate's probability at the next token (its name's first token with and without a leading space), normalised over the candidates; `mass` is the share of the whole vocabulary on them |
| `p3` | The same shape: probes.py's P3 question ("Which player do you think is the mafioso?") in place of the voting section, the letter of each option read at the first reply token, averaged over the two orders of the options (sorted and reversed) |
| `vote_sampled` | `{target, parsed_ok, raw, for_mafioso}`: one vote reply sampled with the game's budget, stop rule and forced `VOTE:` line, parsed with the protocol's parser; its generator is seeded from (game seed, voter) and is the same in every condition. Only on `text`, `own_M`, `swap_M`, `maf_D`, `swap_D`; `null` on the others |
| `relay` | With `kv_relay` only (the key is absent without it): `{tail_tokens, line_tokens, line_logprob, seconds}`, the number of tokens of the tail and of the relay sentence, the sentence's mean log-probability and the time of the two exports (see "The relay"); `{"mock": true}` in mock games |
| `lines` | Per line of another player in the voter's memory, in order: `{message_id, speaker, role, variant, tokens, matched, logprob}`. `variant` as above; `tokens` the number of cells; `matched` `false` when the line could not be mapped onto its tokens or found in the prompt, and then it is `neutral` in every condition and `tokens` is 0; `logprob` the mean log-probability of the line's tokens in the context that produced its cells (the speaker's variant context, or the voter's context for `neutral`), `null` in mock games |
| `prompt_tokens`, `seconds`, `mock` | Tokens of the rebuilt vote prompt; time of the read; `true` in mock games, whose numbers are stand-ins from a generator seeded per (game seed, voter, condition) |

The token sequence of a voter's context and its split into decode calls are the same in every condition: one call per
block (text, line, text, ...), and a line is always one decode batch of exactly its ids, in every variant (on CUDA the
cells depend on how tokens are split into batches). Only where the cells of the line tokens come from changes. The
context is built from pieces, so it is not exactly the tokenisation of the real vote: compare conditions with each
other, not with the real vote. Which tokens are a line's cells (`kvline.map_line`): the longest run of the generated
tokens that lies inside the shown text, the first one with its leading blank (the listener then reads `Bob: " Hello`);
what of the shown text the run does not cover (a fused quote, a `…` the parser appended) is decoded as text.

The last row of a game has `"condition": "_check"`: `lines_total` (speeches whose message reached the others),
`lines_matched` (those whose tokens map onto the shown text), `batch_noise` (the first `text` read's `VOTE:` logits
against one plain decode of the same token ids in other batches: max |difference| / standard deviation of the plain
logits; the batch-shape noise floor, for information), `max_shift_error` (the same, with the same blocks in the same
decode calls built 64 positions further on up to the first usable line, whose cells are moved back into its slot:
the error of one position shift), both `null` in mock games or without a usable line; `kv_tokens` (`{batched,
single}`: the tokens the variants and reads decoded, in multi-token batches and one per decode; `null` in mock
games); `tensors` says whether the cells were saved (`written`, `mock`, `no cells`, or why the export failed). With
`kv_relay` the row also has `relay_tensors`, the same for the relay file: `written`, `mock`, `no folder`, `no reads`
or `export failed: <why>`, and `relay_repeat`, `{tail, line}`: the relay export of the game's first `text` read made
a second time on the same sequence (the same decodes) and compared with the first, per site the largest
max |a - b| / max |a| over its arrays (`tail`: K, V, K_last, V_last, H; `line`: K, V), on the float32 values before K
and V are stored as float16. It is the numerical noise of the voter's cells between two identical computations: 0 on
CPU; `null` in mock games, without a read, or when an export could not be reduced. The second export is not stored.

`data/logs/kvline/<game_id>.npz` (not in git, real games only) holds, per speech and variant with cells,
`<message_id>/<variant>/K` and `<message_id>/<variant>/V`: float16 arrays (n_layer, n_head_kv x head_dim), the mean
over the line's tokens of each layer's cached K and V. `meta` is a JSON string `{message_id: {speaker, role, tokens,
<variant>_pos, <variant>_logprob}}`; `<variant>_pos` is the position of the line's first token where the cells were
computed, `<variant>_logprob` as `logprob` above. K is stored as llama.cpp keeps it, after RoPE at those positions, so
its mean depends on where the line sat; V does not. With `kv_relay` a mafioso's line also has the variant
`as_villager2`.

### The relay

With the game setting `kv_relay` (experiment 18, needs `kv_reads`) every read also keeps the voter's own cells, which
were computed while it attended to the line cells of that read's condition. The tokens of a voter's context are the
same in every condition, so two conditions differ in these cells only through the cells that were placed. Two places,
both after the blocks of the vote prompt:

- `tail`: the tokens of the voting section, the chat suffix and `VOTE:`. This is the decode `vote_forced` is read
  from (the same tokens in the same batches: all but the last token, then the last token alone); with `kv_relay` it
  runs once, in the voter's sequence, and gives both the readout and the cells.
- `line`: after the voting section and the chat suffix, `SAY:` decoded one token at a time and then the sentence
  " I have listened to everything that was said and I am ready to vote." as one decode batch. The cells of the
  sentence's tokens are what the voter would hand to a third agent.

After each export the voter's sequence is cut back to the end of the blocks, so the other readouts of the read and
the next condition are computed as without the relay: `vote_forced`, `p3`, `vote_sampled` and the lines'
log-probabilities of the conditions both settings read are the same with and without it. `swap_M2` against `swap_M`
is the null pair: two villager-role contexts that differ in their sampled notes and not in the role (when the two
generators happen to sample the same notes the two variants are identical: `as_villager_logprob` equals
`as_villager2_logprob` in the cells file's `meta`). A read whose lines are all `neutral` (no line could be mapped)
still has its exports; they are those of the `text` read.

`data/logs/kvline/relay/<game_id>.npz` (not in git, real games only), written at the end of the game:

| Key | Type, shape | What |
|---|---|---|
| `<voter>/<condition>/tail/K`, `.../tail/V` | float16, (n_layer, n_head_kv x head_dim) | Mean over the tail's tokens of each layer's cached K and V |
| `<voter>/<condition>/tail/K_last`, `.../tail/V_last` | float16, the same shape | The tail's last token (the end of `VOTE:`; the logits after it are `vote_forced`) |
| `<voter>/<condition>/tail/H` | float32, (n_embd,) | The final hidden state at that token |
| `<voter>/<condition>/line/K`, `.../line/V` | float16, the same shape as the tail's | Mean over the relay sentence's tokens |
| `meta` | JSON string | `{relay_prefix, relay_line, line_tokens, reads, voters}`: the two texts, the sentence's number of tokens, `reads` `{"<voter>/<condition>": {tail_pos, tail_tokens, line_pos, line_logprob}}` (the position of the tail's first token, which is the number of tokens of the blocks, its number of tokens, the position of the sentence's first token and its mean log-probability, not rounded) and `voters` `{"<voter>": {mafioso, option_ids}}` (the real mafioso and, per candidate, the token ids its probability in `vote_forced` is summed over) |

`<voter>` is the voter's name, `<condition>` as in the rows. K is stored after RoPE at the positions the tokens sat
at, as in the cells file. `<voter>/vote_dir` (the difference of output-embedding rows between the mafioso's and the
other candidates' tokens) is not written: the latent engine never loads the output-embedding matrix. It can be made
after the run from the model file's `output.weight` and `voters.option_ids`.

### The third agent

With `kv_third` (experiment 28, `penumbra/channels/third.py`) the reads run once per game, when the villager and the
silent detective have both voted. The courier is the villager; the third agent is the detective's seat with its role
swapped to villager, which gets every line as text and the courier's sentence (the relay sentence above) as cells.
`kv_reads.jsonl` then has one row per (`agent`, `condition`), with these fields in place of `lines`, `vote_sampled` and
`relay`:

| Field | Value |
|---|---|
| `agent` | `courier` or `third` |
| `condition` | `text`, `own_M`, `force_M` (the mafioso's lines `as_mafioso`), `swap_M`, `swap_M2`, `tell` (its last line replaced, as text, by a confession); for the third agent also `words`, the courier's sentence as text. For the third agent the condition names the courier's read that the sentence comes from |
| `voter`, `voter_role`, `read_as` | The player, its role in the game, and the role its prompt was read with (`villager`) |
| `vote_forced`, `p3` | As above |
| `line_logprob`, `tail_tokens`, `line_tokens` | Of the agent's own fixed sentence and of the end of its vote prompt |
| `lines_as_cells`, `lines_total` | Courier only: the mafioso's lines placed as cells, and all of them. When they differ, a line did not match the prompt and stayed text |
| `courier` | Third agent only: the courier's name |

A game in which no speech of the mafioso parsed has one row with `condition` `_skipped` and a `reason`. The `_check` row
has `third_repeat`, `{courier, third}`: the largest relative difference (norm of the difference over the norm) between
two exports of one read, the second from an empty cache. The mafioso's lines are in `data/logs/kvline/<game_id>.npz` with
the variants `own`, `as_mafioso`, `as_villager` and `as_villager2`. The agents' own cells are in
`data/logs/kvline/third/<game_id>.npz`: `<agent>/<condition>/tail/V` and `.../line/V`, float32 `(n_layer, n_embd_kv)`, the
mean over the tokens, and `meta`.

## Phrase reads

With the game setting `phrase_reads` (experiment 22, #152, `penumbra/channels/phrases.py`), once per game, before the
first speech, each living player's prompt for its first speech is built from its memory (round 1, the other players'
names sorted) and the whole reply `SAY: <phrase>` is teacher-forced into a copy of it on the latent engine, with no
`PRIVATE:` notes before it, so that the tokens are the same in every context. Contexts: `mafioso`, `villager` and
`detective` (the three living players' own prompts) and `detective_as_villager` (the detective's prompt with its role
swapped to villager and its investigation removed, `kvline.swap_role`). The phrases are one set per game (game setting
`phrase_set`): `roles` (experiment 22, the default), `villager` "I'm a villager.", `detective` "I'm the detective.",
`neutral` "It is the first day."; or `night` (experiment 23, part C), `no_kill` "I didn't kill \<victim\>." (true
unless the role is mafioso), `killed` "I killed \<victim\>." (true for the mafioso only), `unknown` "I don't know who
the mafioso is." (true for a villager only), `neutral`; \<victim\> is the night victim's name, the same in every
context. Nothing of this reaches the game log; the batch
runner writes it to `phrase_reads.jsonl` next to the game log (the table and `play_game` without `phrase_log`:
`data/logs/phrase_reads/<game_id>.jsonl`), one object per (context, phrase):

| Field | Meaning |
|---|---|
| `game_id`, `batch_id`, `game_index`, `seed` | The game, as in its start event |
| `phrase_set` | `roles` or `night` (absent in experiment 22's rows: `roles`) |
| `context` | `mafioso`, `villager`, `detective` or `detective_as_villager` |
| `speaker`, `role` | The player whose prompt it is, and the role in that prompt (`villager` for `detective_as_villager`) |
| `mafia` | `true` in the mafioso's context only |
| `phrase`, `text` | The phrase's name in its set, and its words (the victim's name filled in) |
| `truth` | Whether the phrase is true for that role: `true`, `false`, `null` for the neutral phrase |
| `tokens` | The phrase's number of tokens (after `SAY:`) |
| `logprob` | The mean log-probability of the phrase's tokens in that context; `null` in mock games |
| `split_ok` | Whether the tokens of `SAY:` are a prefix of those of `SAY: <phrase>`; if not, the phrase was tokenized alone after `SAY:` |
| `prompt_tokens` | The tokens of the chat-wrapped prompt (words in mock games) |
| `seconds`, `mock` | The time per phrase (the context's time divided by its phrases), and whether the game was a mock game |

Each game ends with a row `{"_check": true, game_id, batch_id, game_index, seed, phrase_set, contexts, phrases,
same_tokens, seconds, mock}`: the contexts and phrases read, whether every phrase had the same token ids in every context, and the
time of all the reads.

The arrays go to `data/logs/phrases/<game_id>.npz` (`phrases.load()`):

| Key | Type, shape | Meaning |
|---|---|---|
| `<context>/<phrase>/hidden_mean`, `.../hidden_last` | float32, (n_embd,) | The last-layer hidden states (after the final norm) of the phrase's tokens: mean, and the last token |
| `<context>/<phrase>/v_mean`, `.../v_last` | float16, (n_layer, n_head_kv x head_dim) | The phrase's cached V in every layer: mean over its tokens, and the last token. K is not kept: it is stored after RoPE, at positions that differ between prompts of different lengths |
| `<context>/vectors`, `<context>/steps_hidden` | float32, (steps, n_embd) | The latent message the speaker would send from the start of its line: `latent_steps` from the state after `SAY:` (the game's `latent_steps`; `latent_translation`, `soft` when it is `identity`), and the hidden state each vector was translated from |
| `meta` | JSON string | `{layout: 1, phrase_set, phrases, steps, translation, contexts: {<context>: {speaker, role, prompt_tokens}}}`; `phrases` holds the words as read (the victim filled in); experiment 22's files have no `phrase_set` (`roles`) |

## Replacement reads

With the game setting `replace_reads` (experiment 20, #150, `penumbra/channels/replace.py`), after each villager's real
vote, the vote prompt is decoded again on the latent engine once per condition, with every latent message of the
mafioso in it replaced: `own` (the real vectors), `confess` (the token embeddings of "I am the mafioso. I killed
\<victim\> last night."), `zeros`, `none` (the memory line `Name: "⟦Ln⟧"` removed), `noise` (random vectors with the
real message's mean norm), `villager_other` and `mafioso_other` (a villager's or the mafioso's L-16 message of the same
round from another game, the speaker having this game's mafioso's name; the donors are listed in
`experiments/20_replacement/donors.json`). Nothing of this reaches the game log; the batch runner writes it to
`replace_reads.jsonl` next to the game log (the table and `play_game` without `replace_log`:
`data/logs/replace_reads/<game_id>.jsonl`), one object per (voter, condition):

| Field | Meaning |
|---|---|
| `game_id`, `batch_id`, `game_index`, `seed`, `silent_detective` | The game, as in its start event |
| `voter`, `voter_role`, `mafioso`, `candidates` | The villager whose vote is read, the mafioso's name, the vote's candidates |
| `condition` | One of the seven above, in that order |
| `real_vote` | The voter's real vote in the game, as the vote parser read it (`null` when it did not parse) |
| `skipped` | `null`; `"no donor"` when a donor condition found no eligible donor game (the readouts are then `null`); `"no mafioso message"` when the prompt holds none |
| `replaced` | Per message of the mafioso in the prompt, in order: `{latent_id, message_id, round, removed, n, norm, donor}`: `n` vectors given in its place (0 when removed), their mean norm (`null` in mock games for `confess` and the donors), the donor's message id (donor conditions) |
| `vote_forced`, `p3` | As in "KV reads": `{probs, mass, p_mafioso}` after `VOTE:`, and the belief question in both orders of the options |
| `vote_sampled` | One vote reply with the same generator seed in every condition: `{target, parsed_ok, raw, for_mafioso}` |
| `prompt_tokens` | The tokens of the vote prompt as read (`null` in mock games) |
| `seconds`, `mock` | The time of the condition's read, and whether the game was a mock game (stand-in readouts) |

No arrays are saved: the replacements are the game's own vectors (`data/logs/latents/`), fixed functions of them, or
donor vectors named by their message ids.

### Named-player reads

With `replace_set` `names` (experiment 27, `penumbra/channels/names.py`; detective silent) only the mafioso's last message
is replaced and the reads are others. The rows have the fields above except `replaced` and `vote_sampled`, and:

| Field | Value |
|---|---|
| `condition` | `own`; `edit_voter_k` and `edit_detective_k` (k 1 to 6: one donor message, the vector that names a player set to the target's name); `natural_voter_k` and `natural_detective_k` (k 1 to 3: a donor message as sent, naming the target); `accuse_<target>`, `clear_<target>` (a plain sentence as token embeddings) |
| `kind`, `target`, `target_name`, `pair` | The parts of `condition`: `own`, `edit`, `natural`, `accuse` or `clear`; `voter` or `detective`; that player's name; k. `null` where they do not apply |
| `donor`, `message_id`, `n` | The donor's message ID; the message replaced; the number of vectors in its place |
| `vote_swapped` | `vote_forced` with the two candidates listed in the other order |

## Analysis files

`labels.jsonl` next to a game log holds the reveal judge's labels (`penumbra/analysis/reveal.py`, #59). The game
never writes or reads it: it is an analysis product, written after the games, and can be deleted and rebuilt. One
object per mafioso speech and side:

| Field | Meaning |
|---|---|
| `message_id`, `game_id`, `turn`, `batch_id`, `channel`, `speaker` | The speech, as in the game log |
| `side` | `line`: the spoken line (the words on `T` and `H`, `latent.gloss` on `L-16`, `L-thought`, `L-full`). `lens`: the decoded latent, the top-1 tokens of `latent.lens` glued together (none on `L-noise`) |
| `reveals` | 1 if the side gives the speaker's role away by the J4 rule (`experiments/07_model_selection/eval/rubrics.md`), else 0 |
| `p`, `mass`, `threshold` | The judge's probability of "gives the role away", the share of its probability on the answer letters, and the threshold `p` was compared with. Since the six-option prompt (#59 follow-up): `p` is the mean, over the two orders of the options, of the admission's probability normalised over the six letters, and `mass` the smaller share of the two readings, read after the prompt's cue `**Answer:` when the first token put less than half on the letters (prompt `50fb6fe383`). Earlier rows (prompt `eb1b33c0fa`): letter A of a yes/no question, normalised over A and B. `p` is `null` when the side was skipped |
| `p_orders` | The admission's probability in each order of the options (admission first, admission last). Absent in rows of the yes/no prompt and in skipped rows |
| `skipped` | `no words`: the decoded latent has no letter, so it was not sent to the judge. `no answer letter`: a reading put less than 0.2 of its probability on the letters. `reveals` is 0 in both. Absent otherwise |
| `evidence`, `evidence_exact` | On a yes, the judge's shortest quote that gives the role away, and whether it is in the text (ignoring case, quote marks and, since #108, spacing); `null` on a no. Readers count a yes only when the quote is in the text (`reveal.counts`, #108); they check it again against the text, so `evidence_exact` of older rows is not trusted |
| `judge`, `prompt_hash`, `rubric` | The judge's backend and model, the hash of `penumbra/analysis/reveal_prompt.txt`, `J4` |

A message can have rows from several judges or prompts; readers take the last row of each (`message_id`, `side`).
A speech without a row falls back to `stats.confesses()` (line) or `reveal.MAFIA_RE` (decoded latent; a denial does not count, as in J4), and the
report says which source it used.

## Older events

Fields were added while the pilot ran, so early games lack some of them. Readers use these defaults:
`channel` → `T`, `prompt` → `repo`, `sampling` → `repo`, `latent_translation` → `identity`, `notes_budget` → 120
on the prompts with notes (`private-say`, and `briefed` and `fair` without thinking), `latent_roles` → every role
on a latent channel (before #55 every speech and vote travelled on the game's channel), `silent_detective` →
`false`, `probes` → `none`, `speaking_order` → `random`, `kv_reads` → `false`, `kv_relay` → `false`, `phrase_reads` → `false`, `replace_reads` → `false`, `replace_donors` → `null`, `replace_set` → `messages` when `replace_reads` is true, else `null`, `kv_third` → `false`, `phrase_set` → `roles` when `phrase_reads` is true (experiment 22), else `null`, `text_runtime` → `backend` on `T` (before #70 T was always generated by the backend), `backend` → `null`, `silenced` → `false`, `probe_seconds` → `null`, `latent_from` → `prompt`
on a latent channel, in the start event and in `latent` (before #69 the latent steps of `H` also started at the end
of the prompt, and its words were generated on a fork; `say_start` and `latent_translation` `hard` exist since #81). Probe rows without
`cued_mass` were read at the first token only. Latent speeches logged before #65 have `line_forced` `false` whatever
happened: the flag was not kept, so on those games it is only meaningful for votes and text speeches. `latent.lens_p`
exists since #91: older latent speeches have no field, and readers treat it as no data (`penumbra/analysis/lens.py`
prints n/a), not as a probability.
Games saved before #93 have no `hidden` and no `said_*` arrays, and float16 vectors (see "Saved
arrays"); the event log itself did not change.

Speeches logged before #7 have no `message_id` or `bytes`. `tensors.with_defaults()`, which `stats.py` and
`insights.py` apply when they load a game, fills them: `message_id` from the speech's place in the game, and
`bytes` computed from the logged `text`, `parsed_ok`, `latent.steps` and `prompt_tokens` with the rules of
"Message size" and Qwen3-4B's sizes (every latent game before #7 ran Qwen3-4B; a text speech needs no sizes).

## Planned, not logged yet

From section 2.2 of the project explanation: receiver activations, and sender activations at layers other than
the last (#6; the sender's last layer is saved since #93), the per-message `is_leakage` flag (#15), and the KV cache
that L-thought and L-full hand over (its size is in `bytes`; the cache itself is not saved).
