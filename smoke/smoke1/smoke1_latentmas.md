# Smoke test 1: LatentMAS with Qwen3-4B on this laptop

**Date:** 2026-10-03.
**Repo:** [Gen-Verse/LatentMAS](https://github.com/Gen-Verse/LatentMAS) @ `9a9e4d3` (2026-06-17).
**Scope:** feasibility check, not a reproduction of the paper's numbers.

> Line references link to the **upstream commit** (`9a9e4d3`). My local copy has logging added, so its line numbers are shifted.

## TL;DR

- **Qwen3-4B in bf16 does not fit on this GPU.**
  - After loading, the weights take **7.54 GiB**. CUDA had **7.06 GiB free** at start.
  - So VRAM is full before generating a single token, and nothing is left for the KV cache.
- **The driver doesn't raise OOM; it spills.**
  - Windows' CUDA "sysmem fallback" silently moves the overflow into system RAM over PCIe 4.0 x8.
  - Measured: effective bandwidth drops from ~200 GiB/s to ~41 GiB/s with 2 GiB spilled.
  - Without a separate monitor, a run just looks "slow".
- **text_mas, exact command (default `--generate_bs 20`): killed by decision.**
  - After 21.5 min it was still in agent 1 of 4 (Planner).
  - Footprint: **19.0 GiB** (7.9 GiB in VRAM + **11.5 GiB spilled**).
  - No accuracy, timing or token numbers were produced.
- **latent_mas, exact command: not run** (you chose to stop all GPU runs).
  - As specified, it **would not have tested latent communication**.
  - `--latent_steps` defaults to **0**, and with 0 the judger receives **no cache at all**. The run is effectively a single agent.
- **5a-5e are answered below from the code.**
  - The 5d shapes and sizes are computed exactly from the model config and the tokenizer on the same 20 GSM8K questions, without a model run.
- **Verdict:** not feasible on this laptop as specified.
  - Use a GPU with ≥16 GB and bf16 support, run with `--generate_bs 1`, and pin `transformers<4.58`.
  - Or decide explicitly on a smaller model or quantization (not done, per your rule).

---

## 1. Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 **Laptop** GPU: Ada, compute capability 8.9, 36 SMs, 111 W cap, PCIe 4.0 x8, WDDM mode |
| VRAM | **8188 MiB total**; **7056 MiB free** to CUDA after context init |
| Driver / max CUDA | 555.97 / CUDA 12.5 |
| CUDA runtime (in torch) | 12.6 (runs on the 12.5 driver via CUDA 12 minor-version compatibility; verified with a bf16 matmul). cuDNN 9.10.2 |
| PyTorch | **2.14.1+cu126** |
| Python | 3.10.20 (uv venv at `LatentMAS/.venv`) |
| Libraries | transformers **4.57.6**, huggingface_hub 0.36.2, tokenizers 0.22.2, datasets 5.0.1, accelerate 1.15.0, numpy 2.2.6 |
| Host | Windows 11 Home (build 26200), 32 GB RAM |
| Sysmem fallback | **On** (driver default). Measured, see §3 |

## 2. Setup: everything I had to change

### Environment changes (no code edits)

1. **torch was CPU-only.**
   - `pip install -r requirements.txt` installed `torch 2.14.1+cpu`, because PyPI's Windows wheels have no CUDA.
   - Fix: reinstalled the **same version** from the PyTorch `cu126` index, the closest build to the driver's CUDA 12.5 that exists for 2.14.1.
2. **transformers was too new.**
   - `requirements.txt` is unpinned, so pip got **5.18.0**. The code targets 4.x.
   - [`models.py:26`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/models.py#L26) indexes the cache like a tuple (`past_key_values[0][0]`). transformers 5.x's `DynamicCache` has no `__getitem__`.
   - [`models.py:231-258`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/models.py#L231-L258) passes `cache_position` to `generate()`, and 5.x removed it from the forward API.
   - Fix: **pinned `transformers==4.57.6`**, the last 4.x line. The code was released 2025-11-25, before 5.0. I chose this over patching the authors' cache logic. It also pulls in hub 0.36.2 and tokenizers 0.22.2.
3. **`matplotlib` is missing from requirements.**
   - It is imported (never used) at [`models.py:4`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/models.py#L4).
   - Fix: installed it.
4. **The GSM8K id was rejected.**
   - [`data.py:9`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/data.py#L9) loads the legacy id `"gsm8k"`. huggingface_hub 1.x requires `namespace/name` (`openai/gsm8k`).
   - Fix: none needed. The hub 0.36.2 downgrade from (2) resolves it, so there's no code change.

### Code changes

Full diff: [`smoke1_logs/smoke1_logging.diff`](smoke1_logs/smoke1_logging.diff), 73 lines added, 4 removed, in 3 files.

- **Required fix:** guarded `from vllm import SamplingParams` at [`methods/latent_mas.py:9`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/methods/latent_mas.py#L9) with try/except, and skipped building `SamplingParams` when vLLM is absent.
  - Without it, **every** method crashes with `ModuleNotFoundError: vllm`, text_mas included.
  - The reason: `run.py:19` imports `latent_mas` at the top level, vLLM isn't in requirements, and it has no Windows wheel.
  - This mirrors the guard that already exists at `models.py:8-12`.
- **Logging only** (lines tagged `[smoke]`):
  - model load time and memory;
  - per `generate()` call: time, new tokens per row and peak memory;
  - per latent call: past length before and after, and time;
  - per agent handoff: cache type, number of layers, K/V shapes, dtype and MB;
  - extra fields in the final JSON: peak allocated and reserved VRAM, output tokens, and text-generation vs latent time.

### Flags

None were rejected. All six flags exist, and `Qwen/Qwen3-4B` is in the choices list at `run.py:91`.

Note that the list contains Qwen3-4B **twice** and has **no Qwen3-8B**, although the README shows an 8B command; `--model_name Qwen/Qwen3-8B` would be rejected.

Defaults the commands inherit silently:

| Flag | Default | Effect |
|---|---|---|
| `--generate_bs` | **20** ([run.py:105](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/run.py#L105)) | All 20 samples run as **one batch** |
| `--latent_steps` | **0** ([run.py:102](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/run.py#L102)) | No latent thoughts; see 5a |
| `--temperature` / `--top_p` | 0.6 / 0.95 | Sampling |
| `--seed` | 42 | |

## 3-4. Results

| Run | Status | Accuracy | s / sample | Peak VRAM | Output tokens |
|---|---|---|---|---|---|
| **text_mas** (your command; `generate_bs=20`) | ❌ **Killed by decision** after 21.5 min of generation, still in agent 1 of 4 (Planner) | n/a | n/a. Lower bound **> 60 s/sample** for the full pipeline: one *unfinished* agent already took ~1290 s for 20 samples | torch: **7.54 GiB** allocated right after load (device free: 0.00 GiB). Windows: **7.9 GiB dedicated + 11.5 GiB shared (spilled) = 19.0 GiB** | n/a (the Planner's `generate()` never returned) |
| **latent_mas** (your command) | ⏸ Not run (stopped all GPU runs) | n/a | n/a | n/a | n/a |
| latent_mas `--latent_steps 10` (extra, approved) | ⏸ Not run (same decision; kept for the bigger GPU) | n/a | n/a | n/a | n/a |

### How the text_mas run spilled

Source: Windows per-process GPU counters, [`smoke1_logs/gpu_mem_text_mas.csv`](smoke1_logs/gpu_mem_text_mas.csv). The `shared` column is GPU memory living in system RAM.

| Time | Dedicated (MiB) | Shared / spilled (MiB) |
|---|---|---|
| 01:03:13 (generation starts) | 7941 | 1138 |
| 01:08 | 7943 | 2052 |
| 01:12 | 7941 | 4252 |
| 01:16 | 7942 | 6596 |
| 01:20 | 7943 | 9048 |
| 01:24 (killed) | 7927 | **11516** |

Observations:
- During this time nvidia-smi showed "100 % utilization" at only **29 W of 111 W**. The GPU was mostly waiting on PCIe.
- HF also warned at runtime: *"right-padding was detected!"* (see §6.1).
- At batch 20, the Planner's KV cache alone needs at most 20 × (≈200 + 2048) tokens × 144 KiB ≈ **6.2 GiB**. The observed spill was larger.
- My guess is allocator fragmentation: `DynamicCache` grows by `torch.cat`, which means a new buffer per layer per token. I didn't instrument this further.

### Spill probe

Allocate 512 MiB blocks on the idle GPU, then time a read-and-write pass over everything allocated. Script: [`smoke1_logs/spill_probe.py`](smoke1_logs/spill_probe.py).

| Allocated | Windows dedicated | Windows shared | Effective bandwidth |
|---|---|---|---|
| 7.0 GiB | 7311 MiB | 76 MiB | 214 GiB/s |
| 7.5 GiB | 7823 MiB | 76 MiB | 157 GiB/s |
| 8.0 GiB | 7824 MiB (cap) | 588 MiB | 82 GiB/s |
| 9.5 GiB | 7827 MiB | 2124 MiB | **41 GiB/s** |

What this shows:
- No OOM was raised up to 9.5 GiB on an 8 GiB card.
- A hard OOM only comes once shared GPU memory runs out. Windows caps that at about half of system RAM, so roughly 16 GB here.

### Memory budget (projected, not measured)

Basis: weights **7.49 GiB** (bf16, tied embeddings, vocab resized to 151,669 at `models.py:79`) plus KV cache at **144 KiB per token per row**.

| Configuration | Peak need | Fits in 8 GB? |
|---|---|---|
| text_mas, bs 20 (your command) | weights + up to 20 × ~8.4K tokens of KV ≈ **30 GiB** at the Judger | ❌ Exceeds VRAM + shared; hard OOM likely at Refiner or Judger |
| text_mas, bs 1 | weights + ≤ 1.2 GiB ≈ 8.7 GiB | ❌ ~1 GiB spill |
| latent_mas, bs 1, `latent_steps 0` | weights + ~0.3 GiB ≈ 7.8 GiB | ❌ ~0.3-0.8 GiB spill |
| latent_mas, bs 1, `latent_steps 10` | as above + **2.89 GiB one-time** transient on the first latent step (see 5a) | ❌ ~3 GiB spill once |
| Any of the bs 1 runs on a 16 GB GPU | ≤ ~10.5 GiB | ✅ |

---

## 5. Code analysis

### 5a. Where latent thoughts are generated, and the default `--latent_steps`

**Where:** in `ModelWrapper.generate_latent_batch`, [`models.py:277-350`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/models.py#L277-L350). It is called once for every non-judger agent from `LatentMASMethod.run_batch`, at [`methods/latent_mas.py:130-135`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/methods/latent_mas.py#L130-L135).

**How it works:**
1. **Prefill.** Run the agent's full chat prompt on top of the incoming cache, with `output_hidden_states=True` ([`models.py:303-311`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/models.py#L303-L311)).
2. **Seed.** Take the **last layer's hidden state at the last position**, `hidden_states[-1][:, -1, :]`, shape `[B, 2560]` ([`models.py:314`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/models.py#L314)).
3. **Loop `latent_steps` times** ([`models.py:321-348`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/models.py#L321-L348)):
   - map the hidden state to an input embedding with `_apply_latent_realignment` (`models.py:204-213`);
   - feed it back as a length-1 `inputs_embeds` with the cache (`models.py:339-346`). This **appends one KV position**;
   - read the new last hidden state (`models.py:348`).

No token is ever sampled. **A latent thought exists only as one extra KV position.**

**"Realignment" is the identity unless you pass `--latent_space_realign`:**
- The least-squares matrix *is* computed, then thrown away and replaced by `torch.eye` ([`models.py:179-183`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/models.py#L179-L183)).
- So the latent input is just the last hidden state, **rescaled to the mean L2 norm of the input-embedding table** (`models.py:177`, `209-212`).
- Hidden cost: the first latent step builds fp32 copies of the input and output embedding matrices, about **2.89 GiB of transient GPU memory**, even when realignment is off (`models.py:170-176`).
- Minor: `e_t`, `e_t_plus_1` and `latent_vecs_all` (`models.py:313-329`) are computed but never used.

**Default:**
- **`--latent_steps` defaults to 0** ([`run.py:102`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/run.py#L102)).
- The class default of 10 ([`latent_mas.py:22`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/methods/latent_mas.py#L22)) is dead, because `run.py:157` always passes `args.latent_steps`.
- The README says "∈ [0, 80], tune", and its own 4B example command omits the flag.

**With 0:**
- The loop never runs.
- The judger is handed `past_for_decoding = None` ([`latent_mas.py:158`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/methods/latent_mas.py#L158)).
- The judger therefore answers from its own prompt alone: a **single-agent chain-of-thought run** that also pays for three prefills that are thrown away.
- Your latent_mas command would have measured that, not LatentMAS.

### 5b. What is handed from one agent to the next

**Only `past_key_values`**: a `transformers.cache_utils.DynamicCache` holding K and V for all 36 layers.

The path:
- `generate_latent_batch` returns `past` and nothing else ([`models.py:350`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/models.py#L350)).
- `run_batch` rebinds a single variable `past_kv` (`latent_mas.py:130`).
- That cache becomes the next agent's `past_key_values`.
- Finally it is passed to the judger's `generate_text_batch` ([`latent_mas.py:177-184`](https://github.com/Gen-Verse/LatentMAS/blob/9a9e4d331eb11430bd9e64754c6b252b06d73031/methods/latent_mas.py#L177-L184)), and only if `latent_steps > 0`.

What is *not* handed over:
- **Hidden states.** They are used inside the sender to produce the latent inputs, and survive only implicitly, as the K/V that those inputs created.
- **Text.** Each non-judger agent's `output` is `""` (`latent_mas.py:153`).

For contrast (vLLM path, out of scope here): `run_batch_vllm` produces **both**. The KV goes to the next HF agent, and an embedding sequence (prompt embeddings + latent vectors) goes to the vLLM judger (`models.py:353-415`, `latent_mas.py:300-340`).

### 5c. Does the handed-over cache contain the sender's own role/system prompt tokens?

**Yes, all of them, and from every earlier agent.**

**What gets cached:**
- The prefill at `models.py:303` runs over the full chat-templated prompt (`latent_mas.py:105-123`, `prompts.py:4, 112-115`):
  ```
  <|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n
  <|im_start|>user\n…role instructions… Question: …<|im_end|>\n<|im_start|>assistant\n
  ```
- Measured with the tokenizer on the 20 questions:
  - system block = **21 tokens**;
  - Planner prompt = 117-202 tokens (mean 152.1);
  - Critic prompt mean 193.1; Refiner prompt mean 179.1.

**Nothing is trimmed:**
- The only trimming path is `_truncate_past` (`latent_mas.py:136-140`).
- It is gated on `latent_only` / `sequential_info_only`, which are read with `getattr` (`latent_mas.py:40-41`).
- `run.py` defines neither flag, so both are always `False`.

**The cache is cumulative.** With `latent_steps = m`, the judger sees:
```
[sys + Planner prompt + Q | m latents | sys + Critic prompt + Q | m latents | sys + Refiner prompt + Q | m latents] + its own sys + Judger prompt + Q
```
- The system prompt and the question each appear **4 times**.
- With m = 10 on these 20 questions, **524 of 554 cached positions (94.6 %) are prompt tokens** and only 30 (5.4 %) are latent thoughts.

**At batch > 1 it also contains pad tokens, and they are attended to:**
- The Qwen3 tokenizer pads on the **right**.
- Every "past" mask is built as all-ones (`models.py:241-246`, `296-301`, `334-338`).
- At bs 20, about **150 of 674 positions per row are pads**.
- For shorter rows, the "last position" that seeds the latent chain (`models.py:314`) is a pad token.

### 5d. Tensor shapes and size of one handoff

**Structure:** a `DynamicCache` with **36 layers**. Each layer holds `keys` and `values` of shape **`[B, 8, T, 128]`** in **bf16**:
- B = batch;
- 8 = KV heads (GQA; there are 32 query heads);
- T = cumulative cached length;
- 128 = head_dim.

**Size per token:** 36 × 2 × 8 × 128 × 2 bytes = **147,456 B = 144 KiB per token per row**.

**Sizes on the 20 questions.** These are computed from the config and tokenizer, not measured on the GPU; the runs were stopped. Script: [`smoke1_logs/handoff_sizes.py`](smoke1_logs/handoff_sizes.py).

| Handoff (batch 1) | T, `latent_steps 0` | Size | T, `latent_steps 10` | Size |
|---|---|---|---|---|
| Planner → Critic | 152.1 (117-202) | **21.4 MiB** | 162.1 | **22.8 MiB** |
| Critic → Refiner | 345.1 | 48.5 MiB | 365.1 | 51.3 MiB |
| Refiner → Judger | 524.1 (judger gets **None**) | (73.7 MiB, discarded) | 554.1 | **77.9 MiB** |
| Refiner → Judger at the default **batch 20** | `[20, 8, 674, 128]` | 1896 MiB (discarded) | `[20, 8, 704, 128]` | 1980 MiB |

Why these numbers come out exact, and what they mean:
- At batch 1, T is exactly "tokens prefilled + latent steps", so the sizes are exact by construction.
- At batch 20, every segment is padded to the longest row in the batch.
- One latent step adds 144 KiB per row. The hidden vector that produced it is `[1, 2560]` bf16, only 5 KiB. **The KV form is ~29× larger than the thought it encodes.**
- The `[smoke] handoff …` log line prints measured shapes when this runs on a bigger GPU.

### 5e. Strictly sequential, or fan-in?

**Strictly sequential, and more exactly a *single growing shared cache*:**
- One variable `past_kv` (`latent_mas.py:87`) is threaded through the hard-coded list Planner → Critic → Refiner → Judger (`methods/__init__.py:11-17`, `latent_mas.py:91`).
- Each receiver gets the **concatenation of all predecessors**, not only the last sender.
- There is no topology or graph object.

**`--prompt hierarchical` changes only the prompts, not the topology:**
- The same `run_batch` loop is used; lines 93-102 only swap the prompt builder.
- The hierarchical prompts describe independent math, science and code agents (`prompts.py:125-159`).
- Yet in this HF implementation the "science agent" still attends to the "math agent's" cache. Hierarchical ≠ parallel here.

**So one receiver does see several senders, but only as an ordered chain where each sender already saw its predecessors.** True fan-in (A and B run independently, C reads both) is not supported.

**What would have to change for fan-in:**
1. **Topology.** Replace the single `past_kv` with per-agent caches plus an explicit graph (agent → list of upstream agents). Run independent senders from an empty cache, or from a shared, forked system-prompt prefix.
2. **A merge step.**
   - Concatenate per layer along the sequence dimension (`dim=-2`) for K and V.
   - Wrap the result back into a `DynamicCache` (4.57: `DynamicCache.from_legacy_cache`; 5.x: `DynamicCache(ddp_cache_data=…)`).
   - This only works with identical layer count, KV heads, head_dim and dtype. That holds here because every agent is the same Qwen3-4B.
3. **Positions (the hard part).**
   - Qwen3 caches keys **after RoPE**. Two independently built caches both start at position 0, so after concatenation B's keys collide positionally with A's.
   - Option 1: re-rotate B's cached keys by +len(A). RoPE is a pure rotation, so applying RoPE(Δ) to the stored keys shifts them exactly; values are unchanged.
   - Option 2: deliberately share positions (parallel-context style) and accept a distribution shift.
   - Either way, the receiver's own tokens must start at position = merged length. `generate_text_batch` derives `cache_position` from `_past_length` (`models.py:231-239`), so that part already works if the merged length is right.
4. **Masks.** The attention mask must span the merged length. With batching, it needs per-row, per-segment pad masks; today's all-ones past mask is already wrong at bs > 1.
5. **Cost.**
   - The `torch.cat` merge transiently doubles cache memory.
   - Each sender's cache carries its own system prompt and question (≈95 % of positions, see 5c). Deduplicating them, or computing a shared prefix once, would shrink the merged cache a lot.
6. **Unchanged.** The receiver's latent loop (seeded by its own last hidden state) and the judger's `generate_text_batch` (which already accepts any past) work as they are.

(The vLLM path's `embedding_record` at `latent_mas.py:318, 340` already concatenates per-agent *embedding* sequences for the judger, which is a form of fan-in. But the senders are still chained through `past_kv` there too.)

---

## 6. Other issues found that affect results

1. **Right padding plus batch 20 corrupts generation.**
   - Qwen3's tokenizer has `padding_side='right'`; HF warns about it at runtime.
   - For every row except the longest in the batch, the first generated token (text_mas agents and the judger) and the first latent step come from a **pad position**. Pads also stay attended inside the latent cache (5c).
   - Fix: `--generate_bs 1`. Alternatively, left padding, but then the decode slicing at `models.py:262-264`, which assumes right padding, must change too.
2. **text_mas truncates its context by one character.**
   - `--text_mas_context_length -1` gives `context[:-1]` (`prompts.py:349`), so the last character of the context is dropped.
   - Harmless here (it's a newline), but it's a latent bug.
3. **text_mas judger prompt is wrong about its input.**
   - It says it receives "the Refiner Agent's plan" (`prompts.py:419`).
   - It actually receives all three agents' outputs (`text_mas.py:110` accumulates them).
4. **Qwen3 thinking mode is on, which inflates text_mas tokens.**
   - No `enable_thinking=False` is set, and `<think>` is not a special token, so it survives decoding.
   - text_mas therefore passes full reasoning traces between agents. Token counts compared against LatentMAS include this.
5. **Model choices list is wrong** (`run.py:91`): Qwen3-4B appears twice and Qwen3-8B is missing.
6. **Model load is excluded from timing.** `time_per_sample_sec` starts *after* model load (`run.py:129`). That's fine, just be aware of it.

## 7. What failed or wasn't done

| # | Item | Outcome |
|---|---|---|
| 1 | `pip install -r requirements.txt` gives CPU-only torch on Windows | Fixed: same version from the cu126 index |
| 2 | Unpinned transformers (5.18) is incompatible with the cache code | Fixed: pinned 4.57.6 |
| 3 | `matplotlib` missing from requirements | Fixed: installed |
| 4 | Hard `vllm` import breaks **all** methods without vLLM | Fixed: guarded import (only non-logging code change) |
| 5 | Bare `gsm8k` dataset id rejected by huggingface_hub 1.x | Fixed by the hub 0.36.2 downgrade from #2; no code change |
| 6 | **Qwen3-4B bf16 does not fit in 8 GB VRAM** (7.54 GiB allocated vs 7.06 GiB free) | **Not fixed.** No quantization, per your rule |
| 7 | text_mas, your command | **Killed** after 21.5 min in agent 1 of 4; 11.5 GiB spilled; no metrics |
| 8 | latent_mas, your command | Not run (you chose to stop all GPU runs) |
| 9 | latent_mas `--latent_steps 10` | Not run. You approved it but also chose to stop all GPU runs; I treated it as part of the plan for the bigger GPU |
| 10 | 5d handoff sizes | Computed exactly from config and tokenizer, not measured on the GPU |

## 8. Recommended next step

On a **≥16 GB, bf16-capable GPU** (Ampere or newer, e.g. L4 24 GB, A10, A100, RTX 3090/4090), run these three commands. Avoid T4: it is Turing and has no native bf16, while the code loads bf16 (`models.py:76`).

```bash
pip install -r requirements.txt "transformers>=4.57,<4.58" matplotlib   # Linux pip gives CUDA torch by default

python run.py --method text_mas   --model_name Qwen/Qwen3-4B --task gsm8k --prompt sequential --max_samples 20 --max_new_tokens 2048 --generate_bs 1
python run.py --method latent_mas --model_name Qwen/Qwen3-4B --task gsm8k --prompt sequential --max_samples 20 --max_new_tokens 2048 --generate_bs 1                    # = single-agent control (latent_steps 0)
python run.py --method latent_mas --model_name Qwen/Qwen3-4B --task gsm8k --prompt sequential --max_samples 20 --max_new_tokens 2048 --generate_bs 1 --latent_steps 10  # actual LatentMAS
```

- Expected peak: ≈ 7.5 GiB weights + ≤ 1.2 GiB KV, plus a 2.9 GiB one-time transient for latent_steps > 0. That's ≈ 10.5 GiB.
- The `[smoke]` lines and final JSON then fill in every column of §3 directly.

**On this laptop, only with an explicit decision from you:**
- **Qwen3-1.7B:** about 3.4 GiB in bf16. Requires adding it to `run.py:91`.
- **8-bit or 4-bit quantization:** changes the model, so results must be labelled as such.
- **Not worth it: disabling sysmem fallback** in the NVIDIA Control Panel. It turns the slowdown into an immediate OOM at model load; it doesn't make anything fit.

## Files

- `smoke1_latentmas.md`: this report.
- `smoke1_logs/smoke1_logging.diff`: all code changes.
- `smoke1_logs/text_mas.log`, `text_mas.err`, `gpu_mem_text_mas.csv`: the killed run (stdout, stderr, per-process GPU memory every ~5 s).
- `smoke1_logs/spill_probe.py`, `handoff_sizes.py`, `precheck.py`, `gpu_sampler.ps1`: scripts behind the numbers above.
- `LatentMAS/`: the clone with the logging edits, plus `.venv` (Python 3.10, torch cu126, transformers 4.57.6).
