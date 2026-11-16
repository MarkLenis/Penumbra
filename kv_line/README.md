# Raw outputs of the KV-line pilot (experiments/17_kv_line, #124)

Qwen3-32B Q4_K_M, llama-cpp-python 0.3.16. Two GPU sessions: a Colab A100 (40 GB), 2026-11-15 22:55 to 2026-11-16
00:37 UTC, code of branch `kv-line-pilot` at 7b7d202 (checks, the secret pre-test, games 1-12 of each run); a Colab
A100-SXM4-80GB (high-memory shape), 2026-11-16 00:59 to 02:16 UTC, code at 7657b3d (games 13-36 of each run; the played
code is identical in the two commits). This branch holds data only and is not meant to be merged.

- `series/`: the 72 games. `kv_line.jsonl` (the event log; the same file is `data/kv_line/games.jsonl` on the code
  branch) and `kv_reads.jsonl`; `smoke.log`, `series.log` and `games13-36.log` are the batch runner's output (games
  1-2, 3-12 and 13-36 of each run).
- `tensors/`: `<game_id>.npz`, the mean K and V of every transplanted line per variant (float16, layers x width).
  Copy them to `data/logs/kvline/` for the cache probe of `experiments/17_kv_line/analyse.py`.
- `secret/`: the secret pre-test, reports and per-trial rows (`FEASIBILITY.md`).
- `feasibility/`: the outputs of `feasibility.py` on the 32B, flash attention off and on.
