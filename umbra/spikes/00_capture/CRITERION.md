# Capture spike: the criterion, written before the run

Stage 0 of the MVP plan (`mvp_plan_2026-11-21.md`, section 9; `first_steps_2026-11-22.md`, step B1). Written on
22 November 2026, before `spike.py` was run on any model. The results go in `README.md`; this file is not edited
after the first run.

## Question

Can Umbra take, through llama-cpp-python 0.3.37 and a thin ctypes layer of its own, the residual stream of every
layer and the K and V of every token from a GGUF model, and can it trust what it took?

## Where

CPU only, in a cloud container: no GPU and no download of a real model (Hugging Face is not reachable from here).
The models are tiny random-weights GGUFs written by `make_models.py` in three architectures that the MVP must
support: `qwen3`, `llama`, `gemma3`. The weights are random, so the logits mean nothing; every check compares one
quantity computed two ways. Weight types: F32, F16, Q8_0 and Q4_K_M (made with `llama_model_quantize`). The part on a
real Qwen3-4B Q4_K_M with CUDA is step B2 and is not covered here.

## Checks and their thresholds

`rel` is `max|a - b| / max|b|` over the compared array.

| # | Check | Pass when |
|---|---|---|
| C1 | residual at the input of every layer, two paths: `llama_get_embeddings_layer_inp` and `cb_eval` (`inp_embd` or the scaled embedding for layer 0, `l_out-(L-1)` for layer L) | rel <= 1e-6 on every layer and token, for every architecture that has `layer_inp`; an architecture without it is recorded, and passes on `cb_eval` alone |
| C2 | capture does not change the computation: 24 greedy tokens without capture, with `layer_inp` on every layer, with `cb_eval` on every layer | the same tokens in all three, and the logits of the prompt within rel 1e-6 |
| C3 | KV through the sequence state blob: a parser for the 0.3.37 layout reads every byte, finds the expected number of cells, layers and widths; V of each layer equals `Vcur-L` from `cb_eval`, K equals `Kcur-L` (post-RoPE) | every byte read, shapes right; rel <= 1e-6 for an f32 cache, <= 1e-3 for an f16 cache; with and without flash attention (V transposed or not) |
| C4 | KV round trip: save a sequence, clear it, restore it, decode the next token | logits equal to those without the round trip, rel <= 1e-6 |
| C5 | layer 0 in two contexts: the same tokens at the same positions after two different prefixes | K and V of layer 0 within rel 1e-6; layer 1 differs (rel > 1e-3), so the check can fail |
| C6 | lens on the last layer: `output_norm` and `output.weight` (or the tied embedding) from the GGUF, applied in numpy to the captured final residual | the same top-1 token as the model at every captured position; logits within rel 1e-4 (F32 weights only; the dequantized weights of the other types are compared on top-1 only) |
| C7 | control vector: a GGUF file in the layout llama.cpp's loader reads (`general.architecture = controlvector`, F32 1-D tensors `direction.N`), parsed by Umbra and applied with `llama_set_adapter_cvec` | the file opens with ggml's own `gguf_init_from_file`; `l_out` of the steered layer moves by exactly the vector (rel <= 1e-6) and earlier layers do not move |

Measured, with no threshold (the tiny models make CPU timings meaningless for a 4B model; B2 measures the real
slowdown): prompt and generation speed without capture, with `layer_inp`, with `cb_eval`; bytes captured per token;
the batch-shape noise (the same tokens in one batch and one by one).

## Verdict

- **GOOD (годится):** C1–C7 pass on `qwen3` and `llama` with F32 and at least one quantized weight type, and on
  `gemma3` through `cb_eval`. Stage 1 (runtime and `doctor`) starts on this path; B2 checks the same on the laptop.
- **GOOD WITH FALLBACK:** everything passes, but only through `cb_eval` (the `layer_inp` path fails or is missing
  where it should be there). Stage 1 uses `cb_eval` as the main path.
- **NOT GOOD:** any of C2–C7 fails on `qwen3` or `llama` and the cause cannot be fixed inside Umbra. The report names
  which fallback is left: `cb_eval` only, a build of llama.cpp of our own, or another llama-cpp-python version.

Any check that cannot be run is reported as not run, with the reason, and does not count as a pass.
