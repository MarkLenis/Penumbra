# Track 0 Spike Decision (`umbra.runtime`)

> Paths in this file are relative to `umbra/`.

**Date:** 2026-12-02  
**Hardware:** Windows 11, NVIDIA GeForce RTX 5070 Laptop GPU (8151 MiB VRAM, Blackwell `sm_120`, driver `617.42`, CUDA UMD 13.4)  
**Runtime tested:** Official `abetlen/llama-cpp-python==0.3.37` (`cu130` wheel, `py3-none-win_amd64.whl`), `gguf==0.19.0`, `numpy==2.5.5`, `nvidia-cublas==13.10.0.20`, `nvidia-cuda-runtime==13.5.37`  
**Models tested:** `Qwen3-4B-Q4_K_M.gguf` (`qwen3`, 36L × 2560, 2382 MiB) and `Llama-3.2-3B-Instruct-Q4_K_M.gguf` (`llama`, 28L × 3072, 1926 MiB)

---

## Decision: **Path A (`llama-cpp-python` + `ctypes`, no C-shim needed)**

Both `llama_set_embeddings_layer_inp` / `llama_get_embeddings_layer_inp` **and** `cb_eval` + `ggml_backend_tensor_get` (from bundled `llama_cpp/lib/ggml-base.dll`) work cleanly on CUDA on both Qwen3 and Llama 3.x with bit-exact determinism, bit-identical cross-agreement (`max_abs = 0.0` across all layers), and `< 1.81×` slowdown.

### How Track B uses Path A
- **Primary capture (`cb_eval` + `ggml_backend_tensor_get`):** Captures `embd`, all `l_out-0..l_out-(L-1)` (including the final pre-norm residual `l_out-(L-1)`), and optionally `ffn_out-L`, `kqv_out-L`, `attn_norm-L`, `Kcur-L`, `Vcur-L`. Copies only requested token slices (e.g. last token `nb - n_embd * 4`) to keep PCIe overhead low (`1.66–1.80×`).
- **Cross-check & fast-path (`layer_inp`):** `llama_set_embeddings_layer_inp(ctx, lid, True)` for `lid in 0..n_layer-1` gives `[embd, l_out-0, ..., l_out-(L-2)]` for all tokens in the batch at **`0.99–1.16×` (near-zero overhead)**, and serves as the independent second capture path for `umbra doctor`'s cross-path verification check.
- **Path C (C-shim):** Not needed for MVP.

---

## The CPU spike of 22 November (`spikes/00_capture/`)

The first spike, CPU only, on 12 tiny random-weights GGUFs (`qwen3`, `llama`, `gemma3` in F32, F16, Q8_0, Q4_K_M), moved
here from `MarkLenis/Umbra` (#165). Re-run on 5 December 2026 in a Linux container (4 CPU threads, llama-cpp-python
0.3.37, `python make_models.py --out <dir> && python spike.py --models <dir> --out <dir>`): the same result as on
22 November, checks C1-C7 pass on 11 of 12 models, and C4 (logits after a KV save and restore) fails on `gemma3` F16
only, as its README explains (sliding-window cache, rel 7.7e-5, top-1 unchanged). Not re-run here: its 16 x 1024
speed model (`--big`), and anything on a GPU.

---

## Verified Install Command (Windows + CUDA 13)

```bash
pip install "llama-cpp-python==0.3.37" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu130 nvidia-cublas nvidia-cuda-runtime gguf
```

*(For older NVIDIA drivers supporting CUDA 12.4/12.5 instead of CUDA 13: use `--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124` + `nvidia-cublas-cu12 nvidia-cuda-runtime-cu12`.)*

---

## Measured Numbers (Spike ran on RTX 5070 Laptop GPU, 8 GB VRAM)

> **Noise-floor unit (`rel`):** throughout this document, `doctor.py`, `contrast.py`, and `FEASIBILITY.md`, `noise_floor` / `rel` is **`max|Δlogits| / std(logits)`**, where `std(logits)` is computed over finite logit entries of the reference pass (not L2 relative error `||Δ||₂/||ref||₂`).

> **Check 3 is not in that unit.** The `noise_floor` row below (`0.081` / `0.058`, `0.044` / `0.055`) was recorded before the unit was fixed and is closer to relative L2 than to `max|Δ|/std`. The re-run of 5 December below gives the floor in both units.

### Re-run on the laptop, 5 December 2026 (#165)

`python spikes/bench_capture.py <model.gguf> --out <name>.json` on the same laptop and driver, `n_ctx` 2048; the JSON
files and the full comparison are in `benchmarks/gpu_laptop_2026-12-05/` (README, "The spike's numbers, re-run").

| Metric | Qwen3-4B `Q4_K_M` | Llama-3.2-3B-Instruct `Q4_K_M` | Table below |
|---|---|---|---|
| VRAM delta on load | `+3102 MiB` (load `7.6 s`) | `+2542 MiB` (load `8.3 s`) | corrected (+2490 / +2032 MiB) |
| Generation, no capture / `cb_eval` capture of `resid` | `97.6` / `53.6 tok/s` (**`1.82×`**) | `128.4` / `78.2 tok/s` (**`1.64×`**) | confirmed (1.66× / 1.80×) |
| `layer_inp` vs `cb_eval`, capture vs none | `max\|d\| = 0.0`, `0.0` | `max\|d\| = 0.0`, `0.0` | confirmed |
| Noise floor, `max\|Δlogits\|/std` (3-chunk / 1-by-1) | `0.110` / `0.120` | `0.112` / `0.110` | corrected: this is the unit `doctor` uses |
| Noise floor, relative L2 (3-chunk / 1-by-1) | `0.020` / `0.020` | `0.026` / `0.028` | the old row's numbers are of neither unit exactly |
| Unembed cold / warm | `8.9 s` / `0.9 ms` | `10.7 s` / `1.1 ms` | corrected (4.19 / 3.84 s cold) |
| Lazy 1-token lens, top-1 matches logits | `1.41 s`, yes | `1.52 s`, yes | corrected (0.92 / 0.89 s) |

The script times the prompt path on a 37-token prompt (`layer_inp` 1.58× and 1.50-1.65× across the four models,
`cb_eval` 1.00-1.17×) in 15 to 25 ms, so those factors are not comparable with the generation factors of Checks 2a and
2b below. The PTX warm-up, `kvcells`, `shift` and `.cvec` rows are not measured by the script and stay as they were.

| Metric | Qwen3-4B (`Q4_K_M`, 36L × 2560) | Llama-3.2-3B-Instruct (`Q4_K_M`, 28L × 3072) |
|---|---|---|
| VRAM delta on load (`n_gpu_layers=-1`) | `+2490 MiB` (load `1.09 s`) | `+2032 MiB` (load `0.95 s`) |
| First-run PTX JIT warmup (`sm_120`, driver-cached) | `24.7 s` | `24.8 s` |
| **Check 1:** Warmed baseline (`prompt` / `gen`) | `1322 tok/s` / `100.9 tok/s` | `1564 tok/s` / `127.0 tok/s` |
| **Check 2a:** `layer_inp` (all `L` layers) | `102.4 tok/s` (**`0.986×`**), `det=exact` | `109.7 tok/s` (**`1.158×`**), `det=exact` |
| **Check 2b:** `cb_eval` (all `L` `l_out-*`) | `60.9 tok/s` (**`1.658×`**), `det=exact` | `70.5 tok/s` (**`1.801×`**), `det=exact` |
| `RMSNorm(l_out-last)` vs `resid.final` | `cos = 0.9999999999999994`, `max\|d\| = 9.5e-7` | `cos = 0.9999999999999991`, `max\|d\| = 9.5e-7` |
| Cross-check `layer_inp` vs `cb_eval` (all `L` layers) | **`max\|d\| = 0.0`** (bit-identical) | **`max\|d\| = 0.0`** (bit-identical) |
| **Check 3:** `noise_floor` (repeat / 3-chunk / 1-by-1) | `0.0` / `0.081` / `0.058` (`argmax` 100%) | `0.0` / `0.044` / `0.055` (`argmax` 100%) |
| `kvcells` `parse_state` (`FA off` / `FA on`) | `v_trans=True/False`, `(36, 20, 1024)` finite | `v_trans=True/False`, `(28, 20, 1024)` finite |
| `kvcells` `shift(-10)` layer-0 K rel after decode | `0.00408` (applied lazily on decode) | `0.00292` (applied lazily on decode) |
| **Check 4:** `.cvec.gguf` + `llama_set_adapter_cvec` | `rc=0`, `s0` exact, `s3 rel=0.852`, `clear` exact | `rc=0`, `s0` exact, `s3 rel=1.732`, `clear` exact |
| **Check 5:** Unembed cold dequant → `f16` cache | `4.19 s` (`741.9 MiB`, tied `Q6_K`), mmap `7 ms` | `3.84 s` (`751.5 MiB`, tied `Q6_K`), mmap `40 ms` |
| Lazy 1-token `lens` (all `L` layers + `L` noise vecs) | **`0.917 s`**, `top1_match = True`, `cos = 0.999992` | **`0.885 s`**, `top1_match = True`, `cos = 0.99999` |

---

## Critical Implementation Contracts Discovered in Track 0

Track B (`umbra/runtime/`) **must** follow these six invariants verified against `llama-cpp-python 0.3.37`:

1. **Windows CUDA 13 DLL Discovery (`runtime/gpu.py`):**
   - `nvidia-cublas` / `nvidia-cuda-runtime` (CUDA 13) place `cublas64_13.dll`, `cublasLt64_13.dll`, and `cudart64_13.dll` under `site-packages/nvidia/cu13/bin/x86_64/` (not `nvidia/*/bin/`).
   - `add_cuda_dll_dirs()` must scan **both** `nvidia/*/bin` and `nvidia/*/bin/x86_64` (plus `CUDA_PATH/bin`), calling `os.add_dll_directory(d)` **and** prepending to `os.environ["PATH"]` (required for `ggml-cuda.dll` transitive loads).

2. **`layer_inp` Bounds & Buffer Shape (`runtime/llama_py.py`):**
   - Valid `lid` range is strictly `0 .. n_layer - 1`. Passing `lid == n_layer` aborts the process with `GGML_ASSERT(t_layer_inp[il] != nullptr)`.
   - `llama_get_embeddings_layer_inp(ctx, lid)` returns a buffer of shape **`(n_tokens_in_batch, n_embd)`** (all tokens of the last decode batch, not only `n_outputs`). For last-token extraction, read row `[-1]`.
   - `layer_inp[0]` equals graph node `embd`; `layer_inp[l]` equals `l_out-(l-1)` for `1 <= l < n_layer`.

3. **Graph Node Names & `flash_attn_type` (`runtime/points.py`, `runtime/llama_py.py`):**
   - `llama-cpp-python==0.3.37` is the verified runtime (pinned in `pyproject.toml [runtime]`; `0.3.16` lacks `llama_set_embeddings_layer_inp` and `llama_set_adapter_cvec` and is flagged `status="not_checked"` by `umbra doctor` / refused by `umbra capture` unless `--allow-untested`). `llama_context_params` in `0.3.37` uses enum `flash_attn_type`: `-1 = auto`, `0 = disabled`, `1 = enabled`.
   - Input embedding graph node name is `"embd"` (not `"inp_embd"`). Residual outputs are `"l_out-0"`..`"l_out-(L-1)"`. Extra hookable nodes available on both Qwen3 and Llama 3: `"ffn_out-L"`, `"kqv_out-L"`, `"attn_norm-L"`, `"Kcur-L"`, `"Vcur-L"`. Note: `kqv_out` has width `n_head * head_dim_v` (e.g. `4096` on Qwen3-4B where `n_embd = 2560`), not `n_embd`.
   - `ggml_backend_tensor_get`, `ggml_get_name`, `ggml_nbytes`, `ggml_nelements` live in `llama_cpp/lib/ggml-base.dll` (sibling of `llama.dll`).

4. **KV Cache State Blob Format in `0.3.37` (`runtime/kvcells.py`):**
   - `llama_kv_self_update` was removed in `0.3.37`. Guard with `if hasattr(L, "llama_kv_self_update"): L.llama_kv_self_update(ctx)`.
   - Position shifts via `llama_memory_seq_add` apply K-rotation **lazily on the next `llama_decode`** (verified: layer-0 K matches to `rel < 0.0041` after decode, not before).
   - Binary format of `llama_state_seq_get_data` changed in `0.3.37`:
     - Prepends an 8-byte header `<2I` = `(magic, seq_id)` before `u32 n_stream`. The magic is one constant, `io_magic = 0xaf143cd8` (`llama-context.cpp:3839` in the vendored llama.cpp of 0.3.37), written by both `state_seq_get_size` and `state_seq_get_data`. An earlier version of this note also listed `0xAF1470D8`; no code path in 0.3.37 writes it, so `parse_state()` accepts only `0xAF143CD8` and refuses an unknown prefix.
     - Inserts 8 bytes `<2I` = `(n_rot_k, n_rot_v)` immediately after `(u32 v_trans, u32 n_layer)` (`llama-kv-cache.cpp:2424-2425`). They are the size of the Hadamard rotation llama.cpp applies to a quantized KV cache (`llama-kv-cache.cpp:311-347`), not RoPE dimensions; they are `(0, 0)` for the f16/f32/bf16 caches of the MVP, and `parse_state()` refuses a non-zero value.
     - `parse_state()` supports both legacy `0.3.16` KV blobs and `0.3.37` layouts cleanly (with strict total-byte verification). Note: restoring a blob saved from `seq A` into `seq B` updates `seq_id` in the header/cell metadata while keeping K/V tensors and positions identical.

5. **Control Vector API (`runtime/cvec.py`):**
   - Use `llama_set_adapter_cvec(ctx, data_ptr, len_floats, n_embd, il_start, il_end)` (`llama_apply_adapter_cvec` is a deprecated alias).
   - `data` is a contiguous float32 buffer of shape `(n_layer - 1, n_embd)` indexed from 1-based layer `il = 1` (`data[il - 1]`), with inclusive range `[il_start, il_end]`. Pass `NULL, 0, n_embd, -1, -1` to clear.
   - Row `data[il - 1]` is added to the output of 0-based block `il` (graph node `l_out-il`), never to `l_out-0`. `direction.N` in a `.cvec.gguf` is row `il = N`. `umbra direction` (like `cvector-generator`) writes the direction measured at `l_out-l` as `direction.{l+1}`, so it is added one block later than where it was measured; `steer` reports both (`steered_layers`, `steered_into`) and reads a pinned probe at `probe_layer + 1` by default. The mock backend adds the row at the same node, and a tiny test checks that both change the same layers.
   - Track A's `export_cvec_gguf(..., one_based=True)` produces GGUF v3 files readable cleanly by `gguf.GGUFReader` and directly loadable into `llama_set_adapter_cvec`.

6. **Unembed Cache & Windows File Locking (`view/lens.py`):**
   - `gguf.GGUFReader` holds an mmap handle on Windows; explicitly close/delete the reader before deleting temporary GGUF files.
   - Cache dequantized `float16` unembed matrix (`output.weight` or tied `token_embd.weight`) as `<cache>/unembed_<sha256[:12]>.f16.npy` (~742–752 MiB for 3B–4B models; warm mmap load 7–40 ms; lazy 1-token all-layer lens + noise control ~0.9 s on CPU).
