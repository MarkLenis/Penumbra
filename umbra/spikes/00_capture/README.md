# Capture spike (stage 0): CPU part

> Moved here from `MarkLenis/Umbra` (`spikes/00_capture/`, commit 96769ac) on 5 December 2026, by the team decision
> of 2 December that package content is edited in Penumbra only (issue #165). The text is as it was: the plans it
> cites (`first_steps_2026-11-22.md`, `mvp_plan_2026-11-21.md`) stay in that repository, and the GPU part and the decision are in [`../../docs/dev/SPIKE_DECISION.md`](../../docs/dev/SPIKE_DECISION.md).

22 November 2026. Step B1 of `first_steps_2026-11-22.md`, stage 0 of the MVP plan. The criterion was written and
pushed before the first run: [CRITERION.md](CRITERION.md).

**Question.** Can Umbra take, through llama-cpp-python 0.3.37 and a thin ctypes layer, the residual stream of every
layer and the K and V of every token from a GGUF model, and can it trust what it took?

**Scope.** CPU only, in a cloud container: no GPU, and no real model (Hugging Face is not reachable from it). Tiny
random-weights GGUFs in three architectures (`qwen3`, `llama`, `gemma3`), each in F32, F16, Q8_0 and Q4_K_M: 12 models,
plus a larger qwen3 (16 layers x 1024, Q4_K_M) for speed only. Step B2 (Qwen3-4B Q4_K_M with CUDA on the laptop) is
not done here.

## TL;DR

**Verdict: GOOD (годится), with two things stage 1 must handle.** C1–C7 pass on 11 of the 12 models, including every
`qwen3` and `llama` model and `gemma3` in F32, Q8_0 and Q4_K_M. One check fails as written: C4 (KV save and restore
give the same logits) on `gemma3` F16 with an f32 cache and no flash attention, rel 7.7e-5 against the threshold of
1e-6. The cause is numerical, not the blob: after a restore, the cells of the sliding-window cache sit in other slots.
Top-1 does not change, and the difference is the size of this model's own batch-shape noise (7.8e-5). With flash
attention the restore is bit-identical.

1. **Residual of every layer, two paths.** `llama_get_embeddings_layer_inp` and `cb_eval` give **bit-identical**
   inputs for every layer and token on qwen3 and llama (rel 0, 8 models). `layer_inp` is **not available on Gemma 3**:
   its graph does not set `t_layer_inp`, and enabling it **aborts the process** (SIGABRT from a GGML_ASSERT). The API
   has no way to ask whether it is supported. So `cb_eval` is the main path, and `layer_inp` is an option for the
   architectures on a list.
2. **Capture does not change the computation.** On all 12 models, 24 greedy tokens and the prompt's logits are
   bit-identical with no capture, with `layer_inp` and with `cb_eval` on every `l_out`, `Kcur` and `Vcur`.
3. **KV per token through the state blob.** The 0.3.16 parser in Penumbra (`kvcells.parse_state`) **does not read
   0.3.37 blobs**. Its `save()` also fails: `llama_kv_self_update` no longer exists. The new parser
   (`capture.parse_seq_state`) reads every byte. K and V equal `Kcur` and `Vcur` from `cb_eval` exactly with an f32
   cache, and within 4.3e-4 with an f16 cache. This holds with and without flash attention, and for the two caches of
   Gemma 3's iSWA.
4. **Lens, layer 0 and control vectors pass everywhere.** The numpy lens of the final residual gives the model's top-1
   at 20 of 20 positions on every model. Layer 0's K and V are the same in two contexts (rel 0), and layer 1 differs
   (0.84 to 1.23). A control-vector file in llama.cpp's layout moves `l_out` of its layer by exactly the vector
   (rel 2.9e-7), and earlier layers do not move.
5. **Cost on CPU.** On the 16 x 1024 Q4_K_M model, `cb_eval` on every `l_out` keeps prompt speed (1.07x) and slows
   generation to 0.72x. With K and V as well, it is 0.89x and 0.59x. `layer_inp` costs nothing measurable (0.95x and
   1.05x). Between two runs the ratios moved by up to 0.2, so read them to one decimal. On the GPU, `cb_eval` adds a device-to-host copy and a graph split per captured tensor, so B2 has to
   measure it there.
6. **Batch shape moves Q4_K_M a lot.** The same tokens in one batch and one by one give the same residual on F32, F16
   and Q8_0 (up to 6.5e-7; Gemma 3 up to 2.1e-4). On Q4_K_M they differ by up to **1.1e-2 (qwen3) and 1.0e-1 (llama)**
   at the last layers. Random weights may amplify this. `doctor` has to measure this floor on every model, and any
   comparison of states has to keep the batch shape fixed or stay above the floor.

## What changed in llama-cpp-python 0.3.37, and what Umbra declares itself

| Item | 0.3.16 (Penumbra) | 0.3.37 | What Umbra does |
|---|---|---|---|
| `llama_set/get_embeddings_layer_inp` | absent | **bound in `llama_cpp.py`** (the plan said it was not; it is, lines 3582–3600) | uses them where the architecture sets `t_layer_inp` |
| Architectures with `t_layer_inp` | — | 32 of 179 graphs in `src/models/` (by file name: qwen3, qwen3moe, qwen3next, llama, granite, lfm2, openai-moe and others); **not gemma3** | `LAYER_INP_ARCHS` holds the two the spike ran (qwen3, llama); nothing else is tried |
| `layer_inp` for `lid = n_layer` (the final residual) | — | accepted by the setter, **aborts** at the next decode on qwen3 and llama | the final residual comes from `cb_eval` (`l_out` of the last layer) |
| Seq state header | none | `u32 0xaf143cd8`, `i32 seq_id` before the cache (`llama-context.cpp:3839`) | parser checks the magic |
| Cache block | `v_trans, n_layer` | `v_trans, n_layer, n_rot_k, n_rot_v`; an optional 12-byte cell `ext` (M-RoPE, PLE) | parser reads both |
| iSWA (Gemma 3) | — | two blocks: full-attention layers, then SWA layers; the SWA block has only the cells inside the window | parser returns one block per cache; the caller maps layers (`map_blocks` in spike.py) |
| Quantized KV | not read | K and V **Hadamard-rotated** in the cache when the type is quantized (`n_rot_k` > 0, `llama-kv-cache.cpp:311`) | not supported yet: parser raises on a quantized type |
| `llama_kv_self_update` | present | **removed**; a K-shift is applied at the next decode | `kvcells.shift` and `save` must be rewritten for stage 1 |
| Graph names | `inp_embd` | token embedding node is `embd`; gemma3 renames it `inp_scaled` | layer 0's input is `embd` or `inp_scaled` |
| One name, many nodes | — | `Kcur-L` labels the K matmul, its reshape and the RoPE output (`MUL_MAT`, `RESHAPE`, `ROPE`) | `take()` keeps the last node per decode, the one that goes into the cache (C3 confirms it); stage 1 should pick by op |

Declared through ctypes by `capture.py`, because `llama_cpp.py` does not bind them: `struct ggml_tensor` (a
`ctypes.Structure`, checked against `ggml_get_name` on the first tensor), `ggml_backend_tensor_get`, `ggml_nbytes`,
`ggml_is_contiguous`, `ggml_get_name`, `ggml_backend_buffer_is_host` and, for the control-vector check,
`gguf_init_from_file`, `gguf_get_n_tensors`, `gguf_get_tensor_name`, `gguf_get_tensor_type`, `gguf_find_key`,
`gguf_get_val_str`, `gguf_free` (all in `libggml-base`).

**Control vectors.** llama.cpp's loader (`common_control_vector_load_one`) reads a GGUF with
`general.architecture = controlvector` and F32 1-D tensors `direction.N`, N >= 1. It adds `direction.N` to `l_out` of
layer N, counting from 0, which is the input of layer N + 1. Two traps for Umbra's documentation:
`direction.{n_layer}` is accepted by the loader and never applied (C7 shows no change), and llama.cpp's
`cvector-generator` writes `direction.{L+1}` from the states of `l_out-L`, so its vector is added one layer later
than where it was measured.

## Results

`rel` = `max|a - b| / max|b|`. The table is `results/*.json`. "C5" is layer 0 / layer 1, "noise" is the largest
difference over the layer inputs between one batch and one token at a time.

| arch | weights | C1 two paths | C2 | C3 KV f32 | C3 KV f16 | C4 round trip | C5 | C6 lens top-1, rel | C7 | noise | |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma3 | F16 | n/a (cb_eval only) | same | 0 | 3.9e-04 | 7.7e-05 | 0 / 0.84 | 20/20, 8.6e-08 | 2.9e-07 | 1.2e-04 | **fail (C4)** |
| gemma3 | F32 | n/a (cb_eval only) | same | 0 | 3.9e-04 | 2.4e-07 | 0 / 0.84 | 20/20, 9.9e-08 | 2.9e-07 | 2.1e-04 | pass |
| gemma3 | Q4_K_M | n/a (cb_eval only) | same | 0 | 4.3e-04 | 1.6e-07 | 0 / 0.87 | 20/20, 4.1e-03 | 2.9e-07 | 3.0e-07 | pass |
| gemma3 | Q8_0 | n/a (cb_eval only) | same | 0 | 3.5e-04 | 0 | 0 / 0.84 | 20/20, 3.2e-03 | 2.9e-07 | 0 | pass |
| llama | F16 | 0 | same | 0 | 3.8e-04 | 0 | 0 / 1.15 | 20/20, 1.2e-07 | 2.9e-07 | 1.7e-05 | pass |
| llama | F32 | 0 | same | 0 | 4.2e-04 | 0 | 0 / 1.15 | 20/20, 1.2e-07 | 2.9e-07 | 1.7e-05 | pass |
| llama | Q4_K_M | 0 | same | 0 | 3.5e-04 | 0 | 0 / 1.23 | 20/20, 1.1e-02 | 2.9e-07 | 1.0e-01 | pass |
| llama | Q8_0 | 0 | same | 0 | 4.0e-04 | 0 | 0 / 1.18 | 20/20, 6.0e-03 | 2.9e-07 | 0 | pass |
| qwen3 | F16 | 0 | same | 0 | 3.8e-04 | 0 | 0 / 0.97 | 20/20, 1.2e-07 | 2.9e-07 | 6.2e-07 | pass |
| qwen3 | F32 | 0 | same | 0 | 3.6e-04 | 0 | 0 / 0.97 | 20/20, 1.3e-07 | 2.9e-07 | 6.5e-07 | pass |
| qwen3 | Q4_K_M | 0 | same | 0 | 3.9e-04 | 0 | 0 / 0.95 | 20/20, 7.3e-03 | 2.9e-07 | 1.1e-02 | pass |
| qwen3 | Q8_0 | 0 | same | 0 | 3.7e-04 | 0 | 0 / 0.96 | 20/20, 5.1e-03 | 2.9e-07 | 0 | pass |

C2 "same": the 24 greedy tokens are the same and the logits bit-identical in every capture mode. C3 holds for both the
transposed V (no flash attention) and the plain V (flash attention). C4 is the largest of three cache settings (f32,
f16, f16 with flash attention). The restore into another sequence id gives the same numbers. The C6 rel above 1e-4 is
on quantized weights, where the criterion asks only for top-1: llama.cpp quantizes the activations for these
matmuls, numpy does not.

**C4 on gemma3 F16, checked further.** The incremental decode run twice in fresh contexts is bit-identical (0), so
the difference is not nondeterminism. Decoding the whole prompt in one batch moves the same logits by 7.8e-5, the
same size as the restore (7.7e-5). The SWA cache holds the same positions before and after the restore (11 to 18),
but in other physical slots, so the non-flash attention runs over a view of another width. The full-attention cache is
unchanged. With flash attention the restore is bit-identical. This is a numerical floor, not a parsing error. Still,
the check fails as written, and `doctor` should report a round trip against the measured noise floor instead of 1e-6.

**Speed and size** (CPU, 4 threads of a Xeon at 2.1 GHz; median of 3; prompt 128 tokens, 32 generated; ratio to no
capture):

| model | `layer_inp` prompt / gen | `cb_eval` resid prompt / gen | `cb_eval` resid + K, V prompt / gen | gen tok/s, no capture |
|---|---|---|---|---|
| big qwen3 16 x 1024 Q4_K_M | 0.95 / 1.05 | 1.07 / 0.72 | 0.89 / 0.59 | 190 |
| tiny qwen3 F32 | 0.98 / 1.01 | 0.96 / 0.62 | 0.94 / 0.42 | 1,951 |
| tiny llama F32 | 0.89 / 0.89 | 0.93 / 0.61 | 0.86 / 0.41 | 2,094 |
| tiny gemma3 F32 | n/a | 1.33 / 0.60 | 1.19 / 0.40 | 2,221 |

On the tiny models a step takes about half a millisecond, so the fixed cost of a Python callback per tensor dominates.
The big model is closer to what a user runs, but it is still CPU. Captured bytes per token: residual of every layer
in f32 = (n_layer + 1) x n_embd x 4 (69.6 KB on the big model). For Qwen3-4B, by the plan's estimate of 36 layers x
2,560, that is about 373 KB per token.

**Not run, or not covered.** No GPU, so no CUDA wheel and no slowdown on CUDA (B2). No real model, so the lens is
checked only as "the right tensor at the right position", not for its meaning. Quantized KV caches are not covered:
they are rotated, and the parser raises on them. Attention probabilities (`kq_soft_max-L`) were not captured. One
ubatch per decode: `take()` would need grouping by graph for prompts longer than `n_ubatch`. Prebuilt CPU wheels for
CI could not be checked: the wheel index is not reachable from the container. The build from source took about 3
minutes on 4 cores.

## What this means for stage 1

- `cb_eval` is the main capture path. It works on every architecture tried, and it is the only one for Gemma 3.
  `layer_inp` is an optional fast path for the architectures on the list. It is cheaper, but it gives only the inputs
  of layers 0 to n_layer - 1.
- `doctor` gets five checks from this spike as they stand (C2, C3, C4 against the noise floor, C5, C6) and one
  measured number, the batch-shape noise. It must never call `layer_inp` on an architecture outside the list, because
  the failure is a process abort, not an error.
- Penumbra's `kvcells.py` has to be ported: the parser to the 0.3.37 layout, and `shift` and `save` without
  `llama_kv_self_update`.
- The name layer (`resid.L` mapped to `l_out-(L-1)` or `embd`, `k.L` mapped to the last `Kcur-L`) should select nodes
  by name and op, because names repeat.

## Files and how to run

```
pip install numpy gguf llama-cpp-python==0.3.37    # CPU build from source, about 3 minutes
python make_models.py --out models --big           # 12 tiny GGUFs + the 16 x 1024 Q4_K_M; models/ is not committed
python spike.py --models models --out results      # about 15 seconds on 4 cores
```

- `CRITERION.md`: the checks and thresholds, written before the run.
- `capture.py`: the thin layer (ggml_tensor view, `EvalCapture`, `layer_inputs`, `parse_seq_state`, control-vector
  files).
- `make_models.py`: the tiny GGUFs (grown from Penumbra's `experiments/17_kv_line/make_tiny_gguf.py`).
- `spike.py`: checks C1–C7, timing, batch noise and the abort probe; `results/<model>.json` and `results/summary.json`.

Penumbra's 0.3.16 code checked against 0.3.37 (`penumbra/channels/kvcells.py`): `save()` raises
`AttributeError: module 'llama_cpp' has no attribute 'llama_kv_self_update'`; `parse_state()` on a 0.3.37 blob raises
`ValueError` (on the header; with the header skipped, it reads `n_rot_k` as a K type: "K type 512 is quantized").
