# Track B acceptance on the laptop, 5 December 2026 (#169, #165)

**Machine.** Windows 11, NVIDIA GeForce RTX 5070 Laptop GPU (8151 MiB, driver 617.42), Python 3.12.10,
`llama-cpp-python==0.3.37` (`cu130` wheel), `nvidia-cublas 13.10.0.20`, `nvidia-cuda-runtime 13.5.37`, `gguf 0.19.0`.
`main` at `da9c2fa` (PRs #161-#163, #186, #187 merged). About 2 GB of VRAM was held by the desktop during the runs.

**Models.** Qwen3-4B Q4_K_M and Llama-3.2-3B-Instruct Q4_K_M (the spike's files), Qwen3-4B Q8_0
(`Qwen/Qwen3-4B-GGUF`), Llama-3.2-3B-Instruct F16 (`bartowski/Llama-3.2-3B-Instruct-GGUF`). SHA-256 of each file is in
its `doctor_*.json` (`model.sha256`).

## The rows of #169 that fit the laptop

| Model | `pytest -m gpu` | `umbra doctor` | noise floor (`max\|Δlogits\|/std`) | VRAM on load | gen, no capture | gen, capture `resid` | capture slowdown |
|---|---|---|---|---|---|---|---|
| Qwen3-4B Q4_K_M | passed | 6 of 6 | 0.112 | +3102 MiB | 97.6 tok/s | 53.6 tok/s | 1.82x |
| Llama-3.2-3B Q4_K_M | passed | 6 of 6 | 0.099 | +2542 MiB | 128.4 tok/s | 78.2 tok/s | 1.64x |
| Qwen3-4B Q8_0 | passed | 6 of 6 | 0.143 | +4803 MiB | 62.7 tok/s | 41.5 tok/s | 1.51x |
| Llama-3.2-3B F16 | passed | 6 of 6 | 0.006 | +6751 MiB | 33.4 tok/s | 17.5 tok/s | 1.90x |

Every slowdown is under the threshold of 3x. `pytest -m gpu` is `tests/test_gpu_e2e.py` (doctor, capture, probe,
direction with `.cvec.gguf` export, steer on each model; Q8_0 and F16 through `UMBRA_GPU_QWEN3` and `UMBRA_GPU_LLAMA3`).
The noise floor is from `doctor`, over its 11 or 12 tokens; `bench_capture_*.json` measures it again over 37 or 38
tokens (0.120, 0.112, 0.109, 0.028). Llama F16 left 239 MiB of the 8151 free (above `GpuWatch`'s default budget of
6.5 GiB, because of the desktop's share); `doctor` passed and saw no spill, but this row is at the limit of the laptop.

Not run here (they need the A100): Qwen3-4B F16, Llama-3.1-8B Q4_K_M and F16.

## The full cycle by hand

Prompts: `inputs/statements.csv`, 28 countries, one true and one false statement of the capital each (56 records, 28
groups, label `is_true`). Commands as in `examples/tutorials/02_q4_against_f16_and_steer.md`; the reports are in
`cycle/` (folders of this machine replaced by `runs/` and `models/`).

| Step | Qwen3-4B Q4_K_M | Llama-3.2-3B F16 / Q4_K_M |
|---|---|---|
| `capture --points resid --at last` | 56 records, 12 s | F16 68 s, Q4_K_M 11 s |
| `probe --preset standard` | reads at L20: AUROC 0.99 (0.98-1.00), words 0.43, layer 0 0.67, p 0.005 | F16 reads at L11: AUROC 1.00 (0.99-1.00), words 0.43, layer 0 0.74 |
| `compare` | not run (one quantization) | mean cosine 0.994 (0.994-0.995), rel. L2 0.108; transfer F16 to Q4 0.992 against 0.992 within Q4 |
| `direction --export` | best L19, AUROC 0.994; layer 35 left out of the export (llama.cpp applies 1..35) | best L11, AUROC 0.994 |
| `steer` (strengths 0, 1, 2, 4; 6 target, 6 neutral prompts) | the answer flips from 1; neutral KL 0.19, 0.78, 2.28: moderate, high, high | F16 vector on Q4_K_M: flips from 1, neutral KL 1.85 and more: high |
| `contrast --transplant` | reads: transplant rel. 1.57 against floor 0.19; noise 5.32, zero 2.46 | reads: 1.49 against floor 0.05 |

`compare` did not report its logits baseline: the runs here carry no logits, and with `--points resid,logits` it
still finds none (#190). `contrast --transplant` without `--suffix` stops with a traceback (#189); the rows above pass
`--suffix " Is that statement true? Answer:"`.

## The spike's numbers, re-run (#165)

`python spikes/bench_capture.py <model> --out bench_capture_<model>.json` on each of the four models. Against the table
of `docs/dev/SPIKE_DECISION.md` (2 December, Q4_K_M):

- **Confirmed:** both capture paths bit-identical (`max|Δ| = 0.0`), capture does not change the output (0.0), the lens's
  top-1 equals the logits', the generation slowdown of `cb_eval` capture (1.82x and 1.64x against 1.66x and 1.80x).
- **Corrected:** the noise floor is 0.112-0.120 (Qwen) and 0.099-0.112 (Llama) in `max|Δlogits|/std`, not 0.044-0.081;
  in relative L2 it is 0.020 and 0.028 (`noise_floor.max_rel_l2`). VRAM on load +3102 and +2542 MiB, not +2490 and
  +2032 (n_ctx 2048 here). The cold unembed cache took 8.9 s and 10.7 s, not 4.2 s and 3.8 s; one lazy lens 1.4 s and
  1.5 s, not 0.9 s.
- **Not comparable:** the prompt-path slowdowns (`layer_inp` 1.58x, `cb_eval` 1.12x) are timed on a 37-token prompt in
  15 to 25 ms, where the spike timed generation; the PTX warm-up, `kvcells` and `.cvec` checks are not in the script.

## Files

`doctor_<model>.json` and `.html` (umbra doctor --json --out), `bench_capture_<model>.json`, `inputs/` (the statements,
the steer and contrast prompts), `cycle/` (the reports of the cycle).
