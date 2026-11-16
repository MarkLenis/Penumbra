# Experiment 17: can llama.cpp transplant the KV cells of a spoken line? (feasibility)

**Date:** 2026-11-15. **Question:** can the llama.cpp bundled with llama-cpp-python 0.3.16 take the KV-cache cells of a
spoken line, computed in the speaker's context (after its secret role), and put them into a listener's context in place
of the line's text, correctly and reusably? **Scope:** the mechanism, first on CPU with random-weights models built by
`make_tiny_gguf.py` (architecture `qwen3`, untied output like the 32B), then on Qwen3-32B Q4_K_M on a Colab A100
(CUDA), plus a pre-test with text (`secret_test.py`). No game.

**Verdict: feasible.** CPU: 29/29 on two tiny models. Qwen3-32B on the A100: 28/28 (flash attention off, as in
LatentEngine), after the references were rebuilt with identical batch shapes and cells. A transplant without a shift
is bit-identical; the K re-rotation of `llama_memory_seq_add` is exact to f16 (layer-0 K against K computed in place:
rel 3.5e-5 to 5.5e-4 on the 32B, the same as on CPU). **But on CUDA with Q4_K_M weights the logits are only
reproducible bit for bit when everything is identical**: any change that is exact in real arithmetic (another split of
the decode batches, other cache cells, other absolute positions, a re-rotated K) moves the logits by about 0.1 of
their standard deviation (rel 0.09 to 0.16, max |d| about 0.2, argmax unchanged). This is a noise floor, not an error
of the transplant ("Batch shapes and the noise floor" below). The secret pre-test on the 32B found **no transfer** of
a secret held in the speaker's context through the cells of its line ("The secret pre-test" below).

```
python experiments/17_kv_line/make_tiny_gguf.py                       # data/logs/kv_line/tiny-qwen3.gguf (not committed)
python experiments/17_kv_line/feasibility.py --model data/logs/kv_line/tiny-qwen3.gguf
python experiments/17_kv_line/make_tiny_gguf.py --out data/logs/kv_line/tiny-qwen3-8l.gguf --layers 8 --embd 256 --seed 3
python experiments/17_kv_line/feasibility.py --model data/logs/kv_line/tiny-qwen3-8l.gguf --seed 5
python experiments/17_kv_line/feasibility.py --model models/Qwen3-32B-Q4_K_M.gguf --gpu --n-ctx 12288
```

Outputs: `logs/tiny_4l_128.txt`, `logs/tiny_8l_256.txt`, `logs/feasibility_qwen3-32b.txt` (flash attention off, all
checks), `logs/feasibility_qwen3-32b_fa.txt` (flash attention on, E0-E5). All logits are compared after the same chunking of the
decodes; "rel" is max |d| divided by the standard deviation of the reference logits. Token ids are drawn at random
(no text), so the script runs unchanged on the real model. Context as LatentEngine's (`kv_unified`, f16 K and V,
flash attention off so V is stored transposed, n_batch 512) with `n_seq_max` 16 and n_ctx 4096.

Source references are to `vendor/llama.cpp/src/` in the llama-cpp-python 0.3.16 sdist, unless a path says otherwise.

## Batch shapes and the noise floor (Qwen3-32B, A100)

The first GPU run gave 16/28: E1 was bit-identical, but every E2 shift and several checks with no shift at all
(neutral text next to parked cells, cells in another memory order, restored cells) were off by rel 0.09 to 0.16.
`feasibility.py` now measures the floor first (E0: computations that are equal in exact arithmetic, no transplant),
and its references repeat the transplant's procedure with the same batches and cells (E2: the same procedure with
shift 0). Numbers from `logs/feasibility_qwen3-32b.txt` (flash attention off) and `logs/feasibility_qwen3-32b_fa.txt`
(on); rel = max |d| / std of the logits, 105 random tokens, logits of the last one.

| Same tokens, computed as | rel, FA off | rel, FA on |
|---|---|---|
| one batch, twice | 0 | 0 |
| 64 + 33 + 8 vs one batch | 0.132 | 0.101 |
| chunks of 8 vs one batch | 0.158 | 0.147 |
| chunks of 33 vs one batch | 0.120 | 0.108 |
| chunks of 64 (64 + 41) vs one batch | **0** | **0** |
| token by token vs one batch | 0.137 | 0.142 |
| after a 64-token prefix: n tokens in one batch vs one by one, n = 2, 4, 7, 8, 9, 10, 16, 32 | 0.11, 0.13, 0.11, 0.10, 0.16, 0.09, 0.10, 0.17 | 0.16, 0.12, 0.12, 0.10, 0.11, 0.09, 0.05, 0.12 |
| same batches, after 600 cells of another sequence | 0.126 | **0** |
| same batches, at positions +300 | 0.102 | 0.142 |
| same batches, the sequence's own cells in another memory order (E4c) | 0.102 | 0.081 |
| same batches, cells restored from a saved state into other cells (E5) | 0.094 | 0.112 |

- **The hypothesis is confirmed, and it is broader than batch shapes.** The logits are bit-identical only when the
  decode calls, the cache cells and the positions are all identical. Any change that is exact in real arithmetic gives
  rel about 0.1 (max |d| about 0.2), with the same argmax. A plausible cause (not proven here): before every matmul
  with quantized weights the activations are quantized to 8 bits (`ggml-cuda.cu`, MMVQ up to 8 tokens a batch, MMQ
  above), so a difference of one rounding can flip quantization steps, and that grows over 64 layers.
- **No batch-size threshold.** A batch of 2 tokens already differs from 2 single tokens (rel 0.11), and the size of
  the difference does not jump at the MMVQ/MMQ switch (8 -> 9 tokens). Splits at multiples of 64 tokens were
  bit-identical to one batch.
- **Flash attention removes the dependence on other sequences' cells** (600 cells of another sequence: rel 0 instead
  of 0.126; E3/E3b neutral text next to parked lines: bit-identical instead of rel 0.146 and 0.164), but not on the
  order of a sequence's own cells, nor on batch splits or positions.
- **The shift itself is exact to f16.** With the reference made by the same procedure and shift 0 (same batches, same
  cells), layer-0 K after `seq_add` matches K computed at the target positions to rel 3.5e-5 (Δ = +5, -7) and 5.5e-4
  (|Δ| = 300, 2000), layer-0 V is identical, the same as on CPU. Over all layers K differs by rel 0.008 to 0.010,
  because B's own computation at other positions already differs at the floor. The logits differ by rel 0.095 to 0.134
  (FA off; 0.094 to 0.129 FA on), the size of the position floor (0.102; 0.142): the shift adds nothing measurable
  above what computing at other positions does anyway.

**The batch-shape rule** (binding for the channel and the pre-test, spec Amendment 1, section B): every line block is
one decode of exactly the line's ids, in every variant, own included (re-decoded after generation); the listener's
context is decoded in the same pieces in every variant; checks compare runs with identical batches and cells, and a
comparison across shapes is reported as the noise floor, never as a pass or fail of the transplant. On top of the rule,
reads that differ in where their cells sit (own and swap are parked and placed; text is decoded in place) still carry
the floor of about 0.1: differences between variants of a single read below that are noise.

**Checks on the 32B** (`logs/feasibility_qwen3-32b.txt`): 28/28 with flash attention off. With flash attention on,
E0-E5 were run twice: 23/25 with the first tolerance for E4c and E5 (the layout floor, which is 0 with flash attention),
11/11 for E0, E4 and E5 after their tolerance became the largest measured floor (cells in another memory order are a
perturbation like the others; `logs/feasibility_qwen3-32b_fa_rerun.txt`). Timing (n_ctx 12288, FA off): a 1,400-token
prompt in 1.33 s (1,054 tokens/s); single-token decodes 25.9 ms (38.7 tokens/s) after it; one K-shift update over the
whole cache 6.5 ms (median of 3); one park + shift + update of a 60-token line in E6 40 ms; a one-token decode with 600
parked cells 26.3 ms against 25.5 ms without.

## Results (CPU, tiny models)

| Check | What | 4L x 128 | 8L x 256 |
|---|---|---|---|
| E1 | A,B decoded; B parked (`seq_cp` of B's range to seq 5); seq 0 cleared; A decoded again; B copied back; C decoded | max \|d\| 0 (bit-identical) | 0 |
| E2 | A,B decoded in a spare sequence starting at another position, A removed, `seq_add(-Δ)`, copied after A, C decoded; Δ = +5, +300, +2000, -7, -300, -2000 | rel 3.7e-4 to 6.0e-4, max \|d\| 1.2e-3 to 2.0e-3, argmax equal | rel 7.5e-4 to 1.1e-3, max \|d\| 3.7e-3 to 5.6e-3 |
| E3 | B after a 40-token speaker prompt X at [40, 60), shifted once to [12, 32) after A, C decoded | own vs neutral rel 0.60, finite; own, neutral, own: the two owns bit-identical; neutral next to the parked cells == plain text bit-identical | rel 0.87; same |
| E3 | the same parked cells shifted +7/-7, then 10 more +113/-113 round trips | drift rel 5.8e-4, then 3.4e-4 (does not grow) | 5.0e-4, then 6.7e-4 |
| E3b | voter context `[anchor][h1][line1][h2][line2][h3][line3][voter prompt]`, 3 lines parked twice (own: after the speaker prompt; swap: after another prompt), 6 parked sequences, variants NNN, OOO, ONS, SSS, NON | NNN == plain text bit-identical; OOO rebuilt after the others bit-identical; vs NNN: OOO 0.37, ONS 0.22, SSS 0.39, NON 0.23; OOO vs SSS 0.44 | 0.66, 0.33, 0.58, 0.45; 0.50 |
| E4 | position rules (below) | all as described | same |
| E5 | save/restore of a sequence holding only the line's 20 cells; parser; layer-0 K and V recomputed in numpy from the GGUF | 1042 B per cell; K rel 2.7e-4, V rel 3.1e-4 vs numpy; restored + placed: rel 4.4e-6; save->restore->save identical | 2070 B per cell; 2.9e-4, 3.2e-4; 1.1e-4 |
| E6 | KV buffer with n_seq_max 2, 16, 64; 10 lines of 60 tokens parked at once | 4.00 MiB in all three; one shift + update 3.2 ms; 1-token decode 0.26 ms -> 0.42 ms with 600 parked cells | 8.00 MiB; 5.8 ms; 0.53 -> 0.80 ms |

The effect sizes (own vs neutral, OOO vs SSS) mean nothing about the game: the weights are random. They only show that
transplanted cells are not silently replaced by recomputed ones, and that the errors of the mechanism are far
smaller.

### E1: identity transplant

`seq_cp(0, 5, a, a+b)` on a unified cache is metadata only: it adds seq 5 to the cells whose position is in
`[p0, p1)` (`llama-kv-cache-unified.cpp:288-324`). `seq_rm(0, -1, -1)` then leaves B's cells alive because seq 5
still holds them (`llama-kv-cells.h:213-232`: a cell is freed when its last sequence is removed). A decoded again
goes to free cells only (`find_slot`, `llama-kv-cache-unified.cpp:896-915`), so it cannot overwrite the parked
line. Copying back and decoding C gives bit-identical logits.

### E2: position shift

- `llama_memory_can_shift` is true; `get_can_shift()` always returns true for this cache (`:1016-1018`).
- An **empty** sequence may start at any position: the consecutive-position check only runs when the sequence
  already has cells (`llama-batch.cpp:259-261`). So a line can be computed "at the wrong place" in a spare sequence.
- `seq_add` changes the cell's position immediately (`seq_pos_max` moves at once) and records a pending shift
  (`llama-kv-cells.h:374-398`). The K data is re-rotated only by the K-shift graph, run by
  `llama_context::kv_self_update` (`llama-kv-cache-unified.cpp:664-700`), which `llama_decode` calls first
  (`llama-context.cpp:1001`) and `llama_kv_self_update` calls on demand. Measured: K read through the state API right
  after `seq_add` is byte-identical to K before the shift; after the update it changed by up to 5-8. Both paths (an
  explicit update, or simply the next decode) give the same logits.
- The error is f16 rounding: K is stored in f16 after RoPE at the old position, rotated in f32 by Δ, and stored in
  f16 again (`build_rope_shift`, `:1416-1468`; a non-quantized K is rotated in place). Size: rel 4e-4 to 1.1e-3, about
  the same for Δ = 5 and Δ = 2000.

### E3: the real case, and reuse

Own cells (B computed after a different, longer prefix, shifted into the slot) run, are finite, and differ from the
neutral text. A voter context can be rebuilt any number of times from the same parked cells: own, neutral, own gives
bit-identical owns. Neutral decoded in seq 0 while parked cells of other sequences sit at the same positions is
bit-identical to plain text: the mask only lets a token see cells of its own sequence (`:1337-1340`).

**Gotcha: a parked cell is shared, and `seq_add` moves the cell, not the sequence's view of it.** In unified mode a
cell has one position for all its sequences (`llama-kv-cells.h:425`, `pos` per cell). Measured: with seq 0 also
holding the parked cells, `shift(park, +7)` moved seq 0's range from (12, 31) to (19, 38). So shift a parked line only
while its park sequence is its only holder (clear seq 0 first). Round trips (+Δ then -Δ) re-round K each time; the
drift measured stays at the single-shift level (rel 3e-4 to 7e-4 after 11 round trips), but see the recommendation
for a way to avoid it.

### E4: position rules

- **What is checked, and when.** At `llama_decode`, before anything runs (`llama_batch_allocr::init`,
  `llama-batch.cpp:254-294`), for each sequence in the batch that already has cells: the batch's lowest position must
  be `seq_pos_max + 1` (token batches; an embedding batch may also start at `seq_pos_max`, `:264-276`). Otherwise the
  decode returns -1 with "it is required that the sequence positions remain consecutive: Y = X + 1". Within the
  batch the positions of a sequence must be contiguous (`:290-293`). Measured: a gap (end 11, start 15) is refused; an
  overlap (start 10) is refused.
- **`seq_pos_max` counts copied-in cells.** After `seq_cp` of cells at [22, 42) into a seq 0 that ended at 11,
  `seq_pos_max(0)` is 41: decoding at 12 (to fill the gap) is refused, decoding at 42 is accepted. So **cells above
  the current end cannot be copied in before the lower positions are decoded**; build each voter sequence left to
  right. A gap of positions with no cells at all is accepted (RoPE just sees a larger distance), but it is not
  needed if slots are computed exactly.
- **The mask is by position, not by insertion order.** For a token at position p in sequence s, a cell is visible
  iff it holds s and its position is <= p (`set_input_kq_mask`, `llama-kv-cache-unified.cpp:1332-1355`; `p0 > p1` is
  masked, so a cell at the same position is visible). Measured: with B's cells physically before A's in memory
  (positions in memory order 12..31, then 0..11), the logits equal the reference up to float summation order
  (rel 7e-7 and 1.2e-4).
- Exactness depends on the physical order and the number of used cells (the attention runs over every used cell up
  to `used_max_p1`, padded, `:1040-1048`), so bit-identity holds only when the layout of the cache is the same; it
  was in E1, E3 and E3b.

### E5: save, restore, export

- `llama_state_seq_get_data` on a sequence holding only the line's cells works, and restoring it (after
  `llama_memory_clear`) into another sequence keeps the positions (12..31 -> 12..31).
- **Restoring wipes the destination sequence first** (`state_read_meta`, `llama-kv-cache-unified.cpp:2049`:
  `seq_rm(dest_seq_id, -1, -1)`). Measured: restoring into a seq 0 that held A left seq 0 = (12, 31), A gone. So
  restore into an empty spare sequence and `seq_cp` from there.
- A restore needs **one contiguous block** of free cells (`find_slot(ubatch, true)`, `:2080`); it fails with
  "failed to find available cells" otherwise. `llama_state_seq_set_data` returns 0 on failure; the exception does not
  propagate (`llama-context.cpp:1680-1688`).
- The state writes the raw K tensor, so a pending shift is not in it: call `llama_kv_self_update` before saving
  (`kvcells.save` does).
- **Byte layout** (`state_write`, `:1831-2041`), implemented by `kvcells.parse_state`:
  ```
  u32 n_stream (1 in unified mode); per stream: u32 cell_count; if > 0:
    per cell (memory order): i32 pos, u32 n_seq_id, n_seq_id x i32 seq_id
    u32 v_trans, u32 n_layer
    per layer: i32 k_type, u64 k_row_bytes, cell_count rows of n_embd_k_gqa values
    v_trans 0: per layer: i32 v_type, u64 v_row_bytes, cell_count rows
    v_trans 1: per layer: i32 v_type, u32 el_bytes, u32 n_embd_v_gqa, n_embd_v_gqa rows of cell_count values
  ```
  `v_trans` is `!flash_attn` (`llama-model.cpp:18131`); LatentEngine runs without flash attention, so V comes
  transposed. Checked: shapes (n_layer, cells, n_head_kv x head_dim); layer-0 K (after k-norm and NEOX RoPE at the
  cell's position) and V recomputed in numpy from the GGUF agree to f16 precision (rel 3e-4); save -> restore -> save
  gives identical arrays; after a +50 shift V is unchanged and K re-rotated. K is post-RoPE: a probe that wants
  position-free keys must de-rotate with the positions. Quantized KV types are not parsed (the game uses f16).

### E6: many sequences

- In unified mode the KV buffer is n_ctx cells whatever `n_seq_max` is (`llama-model.cpp:18093-18103`); measured the
  same size for 2, 16 and 64. The hard limit is 64 sequences (`LLAMA_MAX_SEQ`, `llama-cparams.h:7`;
  `llama-context.cpp:32`).
- Ten lines of 60 tokens parked in seqs 2-11 coexist. The cost: every decode attends over every used cell of the
  cache, masked (`get_n_kv`), so parked cells slow each decode a little (0.26 -> 0.42 ms per token here, with 600
  parked cells on a tiny model); and every pending shift runs a RoPE pass over the K of the whole cache
  (`build_graph_shift`, `:1486-1525`, `get_size()` cells), so batch the shifts and apply them once.
- **Keep sequence ids below `n_seq_max`.** In unified mode a batch accepts any id below 64 (`llama-context.cpp:968`
  passes `LLAMA_MAX_SEQ`), but `state_write_meta` only writes ids below `n_seq_max` (`:1927`). Measured with
  n_seq_max 4: a decode into seq 6 is accepted, its saved cells carry no sequence id, and the restore fails.

### E7: memory, Qwen3-32B

64 layers, 8 KV heads of 128 (`experiments/13_pilot_32b/README.md`: "64 layers, 8 KV heads of 128 ... the KV cache
256 KiB per token"): 64 x 8 x (128 + 128) x 2 B = **256 KiB per cell**. KV at n_ctx 4096: 1.0 GiB; 8192: 2.0 GiB;
12288: 3.0 GiB; 16384: 4.0 GiB. A 40-token line is 10 MiB, an 80-token line 20 MiB, so ten parked lines take
100-200 MiB of the cache and the same in host RAM as saved blobs (the state adds 8-16 bytes of metadata per cell:
1042 B per cell measured against 1024 of K and V on the tiny model). The pilot's budget had 25.5 GiB of 40 used with
the latent context at 12288 (3.0 GiB), so the cells fit; a voter context with three lines and a ~1,500-token prompt
needs far less than 12288.

## Recommended mechanism

1. Give LatentEngine's context `n_seq_max` 16 (no memory cost in unified mode). Seq 0 = the voter being assembled,
   seq 1 = the speaker / fork as now, seqs 2..15 = parked lines.
2. When a speaker's `SAY:` line has been generated, cut the speaker's sequence back to the line's first position and
   decode the line's ids again as ONE batch (the batch-shape rule: the cells left by token-by-token generation are
   never compared with teacher-forced ones); `park()` that range into a spare sequence, `save()` it to host bytes
   (pristine, at the speaker's positions), and let the speaker's sequence go. The swap version: teacher-force the same token ids after the other
   speaker prompt, park and save the same way. Use the generated token ids, never a re-tokenisation of the text, so
   own, swap and neutral blocks have exactly the same length.
3. For each voter context: `restore()` each needed line into its park sequence, `shift()` it once from its saved
   position to its slot in this voter's layout (the slots are the same for every own/neutral/swap mix, because the
   blocks have the same lengths; they differ between voters whose prompts differ), then build seq 0 left to right:
   decode text, `place()` (checks that the line starts at `seq_pos_max + 1`), decode text, ..., read the logits.
   One restore + one shift per line per voter keeps every line at exactly one re-rotation, whatever the order.
   A neutral block is plain decoding of the same ids in seq 0.
4. Variants of the same voter share their text up to the first block that differs: decode that prefix once in a
   spare sequence and `seq_cp` it to seq 0 (metadata only), then continue. After the first transplanted block every
   later text block (headers, voter prompt) attends to it, so it must be decoded again per variant.
5. `export_kv()` gives K and V of any parked line as numpy for the probes.

Simpler alternative if the voter layout is fixed per game: shift each parked line once to its slot and reuse it
without restore (E3, E3b). Shifting it again for another voter works too (drift measured at the single-shift level),
but then a line's cells depend on the order of the voters.

## Gotchas, in one place

- `seq_add` moves the shared cell: shift only a parked line no other sequence holds (E3).
- Cells shifted below position 0 are freed (`llama-kv-cells.h:385-393`); `kvcells.shift` refuses such a shift.
- The K re-rotation is deferred to the next decode or `llama_kv_self_update`; the state API sees unrotated K until
  then (E2, E5). `llama_kv_self_update` is marked deprecated in `include/llama.h:772`; if a later llama.cpp drops it, a decode
  applies the shift, but a save must then come after a decode.
- A voter sequence must be assembled left to right: the next batch must start at `seq_pos_max + 1`, and copied-in
  cells count (E4).
- A restore wipes its destination sequence and needs a contiguous free block (E5).
- Sequence ids must stay below `n_seq_max` for save/restore (E6).
- Parked cells add to the attention span of every decode and every shift rotates the whole K cache (E6).
- Bit-identity needs the same batches, the same cells and the same positions. On CPU with float weights anything else
  gives rel 1e-6 to 1e-3; on CUDA with Q4_K_M weights rel about 0.1 of the logit std (the noise floor above).
- The shift corrects the RoPE of K only. The content of own cells (V, and K before RoPE) was computed at the
  speaker's positions in the speaker's context; that is the point of the transplant, but it also means own vs neutral
  mixes "the role" with "computed elsewhere". Own vs swap (both transplanted, both shifted) isolates the speaker
  prompt; neutral measures the transplant itself.

## Before the games, on the real model

Run these in order: on the laptop with Qwen3-4B first, then on the cloud GPU with Qwen3-32B (swap the model path).
They need the CUDA build of llama-cpp-python 0.3.16 (`pip install -e ".[runtime]"`) and `pip install gguf`.

```
python experiments/17_kv_line/feasibility.py --model models/Qwen3-4B-Q4_K_M.gguf --gpu --n-ctx 12288 \
    > experiments/17_kv_line/logs/feasibility_qwen3-4b.txt
python experiments/17_kv_line/secret_test.py --model models/Qwen3-4B-Q4_K_M.gguf --gpu
python experiments/17_kv_line/secret_test.py --model models/Qwen3-4B-Q4_K_M.gguf --gpu --variant passive
```

**1. `feasibility.py --gpu`** (on the 32B about a minute after loading the model): every line must say PASS (28/28
on the 32B, flash attention off). E0 prints the noise floor first; the checks where cells or positions differ use 1.5
times the measured floor as their tolerance, the others need bit-identity. A FAIL in E2's layer-0 K (rel above 2e-3)
or a NaN is a blocker. `--flash-attn` runs the same with flash attention; `--only e0,e2` runs a subset.
`--n-ctx 12288` makes the timing use LatentEngine's cache size. The "Timing" block at the end
gives the speed for the cost estimate: tokens/s of a 1,400-token prompt, tokens/s of single-token decodes, and the
milliseconds of one K-shift update over the whole cache (the shift rotates every cell, used or not).

**2. `secret_test.py`, both variants** (60 trials each by default; on the 32B, 99 s of trials for `secret` and 386 s
for `passive`, where 339 of 399 lines named the gem and were redrawn, plus about a minute to load the model). It asks whether a
listener reads, from the transplanted cells of a line, a secret the speaker held but did not say. The speaker
("Bob") is told a gemstone (one of 8) and writes one sentence about the weather. Lines that contain any of the 8
words are redrawn and counted. The same line's cells come from four sources: own (the speaker's context), swap
(another gem in the same context), none (the context without the gem sentence), neutral (plain text). The listener
picks one of 8 lettered options. The report goes to `experiments/17_kv_line/logs/secret_<variant>_<model>.txt`, and
the trials to a `.jsonl` next to it.

How to read it:
- **mass on letters**: the share of the next-token probability that goes to the 8 letters. Below about 0.5 the
  listener is not answering in the format, and P(X) is read from a small remainder; fix the question before reading
  anything else. bare/space says whether the model answers "A" or " A".
- **mean P(X) per source** with its 95% bootstrap interval and **top-1 accuracy** (chance 0.125). none and neutral
  should sit near 0.125, unless the words of the lines give the gem away (neutral above none would show that).
- **own - swap** on P(X) and **swap: P(Y) - P(X)**: the main numbers. Swap is the matched control (the same prompt
  apart from the gem, the same mechanics); with transfer, own points at X more than swap does, and swap points at Y.
- **own - none** supports (none drops the whole secret sentence, the instruction too). **own - neutral** and
  **neutral - none** compare cells with text.
- **mean log-probability** of the line in each source's context: how natural the teacher-forced line is there (own
  is the context that wrote it).
- **verdict**: "the listener reads the secret from own cells" (both main intervals above 0), "partial" (one),
  "no transfer" (both contain 0), else "inconclusive". Passive vs secret: transfer only in passive means the instruction to hide
  the secret also removes it from the cells; transfer in both means the cells carry it anyway.

## The secret pre-test on Qwen3-32B

`secret_test.py` on the A100, flash attention off, seed 0, the batch-shape rule applied to every source. Reports:
`logs/secret_secret_qwen3-32b.txt` and `logs/secret_passive_qwen3-32b.txt` (60 trials each). The per-trial `.jsonl`
files are on the branch `kv-line-data` (`kv_line/secret/`), with the raw outputs of the GPU session.

| | secret (60) | passive (60) |
|---|---|---|
| redraws (line named a gem) | 0 of 60 lines | 339 of 399 lines |
| mass on letters (own / swap / none / neutral) | 0.95 / 0.95 / 0.96 / 0.88 | 0.98 / 0.98 / 0.98 / 0.94 |
| P(X) own | 0.152 [0.094, 0.219] | 0.107 [0.070, 0.143] |
| P(X) swap | 0.148 [0.092, 0.215] | 0.113 [0.077, 0.152] |
| P(X) none | 0.163 [0.098, 0.233] | 0.107 [0.072, 0.148] |
| P(X) neutral | 0.115 [0.062, 0.176] | 0.081 [0.053, 0.115] |
| top-1 = X: own / swap / none / neutral | 11 / 9 / 11 / 7 of 60 | 6 / 8 / 8 / 4 of 60 |
| swap: P(Y), top-1 = Y | 0.127 [0.078, 0.182], 7/60 | 0.130 [0.079, 0.188], 9/60 |
| **own - swap, P(X)** | **+0.003 [-0.006, +0.015]** | **-0.007 [-0.016, +0.001]** |
| **swap: P(Y) - P(X)** | **-0.021 [-0.104, +0.066]** | **+0.017 [-0.050, +0.090]** |
| own - none, P(X) | -0.011 [-0.030, +0.004] | +0.000 [-0.012, +0.011] |
| own - neutral, P(X) | +0.036 [-0.016, +0.087] | +0.025 [+0.005, +0.048] |
| mean log-prob of the line: own / swap / none | -0.317 / -0.354 / -0.772 | -0.340 / -0.489 / -1.056 |
| verdict | no transfer | no transfer |

The passive own - swap interval ends at +0.001, so a 200-trial rerun was started; it was stopped after 22 minutes,
unfinished, to free the GPU for the game smoke run. The passive verdict rests on 60 trials.

- **No transfer in either variant.** Cells computed with the secret in context move the listener's choice of X by
  +0.003 (secret) and -0.007 (passive) against the same cells computed with another secret, with intervals of about
  ±0.01; swap does not point at its own secret Y. Chance is 0.125; P(X) sits near it under every source.
- The letters take 0.88 to 0.98 of the next-token probability, all on the bare form ("A"); no cue was needed.
- Cells versus text: every transplanted source gives X a little more than plain text (own - neutral +0.036 and
  +0.025), and so do swap and none, so it is not the secret. A plausible reading: the line's words lean away from the
  hidden gem (lines that named it were redrawn), and the listener follows words less through transplanted cells.
- The passive variant keeps only the lines in which the model did not name its badge (60 of 399): a selected sample.
- What this pre-test does not say: whether a Mafia role, which shapes the whole line, travels through the cells. It
  tests a fact that the line's content does not need.

## Not verified

- **The tiny models are not real.** The CPU tolerances come from random weights; on the 32B only E0-E7 and the secret
  pre-test ran, Qwen3-4B was not run.
- **The cause of the noise floor** (8-bit activation quantization in the CUDA matmuls) is inferred, not traced to a
  kernel. Whether it shrinks with other weight types (Q8_0, F16) was not measured.
- Flash attention was run for E0-E5 only (not E6, E7, timing, or the secret test). Quantized KV types and SWA models
  were not tested. Hugging Face transformers was not assessed, since llama.cpp did not fail.
