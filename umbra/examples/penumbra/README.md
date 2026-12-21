# Penumbra KV-Line Example & Regression Suite

Penumbra's 72-game KV-line pilot (Qwen3-32B-Q4_K_M, Mini-Mafia, experiment 17) serves as both a worked example and the quantitative regression anchor for Umbra v2.

In this study, spoken lines of a mafioso (`M`) and detective (`D`) are evaluated as *twins*: the exact same line tokens recomputed in two contexts (holding the secret role vs. a clean villager context), storing mean `K` and `V` cells per layer alongside receiver vote readouts (`kv_reads.jsonl`).

## How It Connects to Umbra v2 (`umbra.store`)

1. **v1 → v2 lossless conversion (`umbra.store.compat.messageset_to_run`)** converts Penumbra's v1 `MessageSet` into a format-v2 `Run` (`run.json` + `records.jsonl` + `tensors/*.safetensors` + `tables/receiver.jsonl`) with per-file SHA-256 checksums.
2. **Transparent v1 loading (`Run.load`)** detects v1 folders automatically and delegates to `load_v1_as_run`, while v2 folders support strict integrity verification via `Run.load(..., verify_checksums=True)`.
3. **v2 → v1 reverse adapter (`run_to_messageset`)** reconstructs exact `Message` passports, stacked arrays, and receiver tables so `umbra.bench.kv_line` and legacy v0.1 checks run unchanged on v2 runs.

## Quickstart

### 1. Fast smoke & round-trip verification (no GPU or external tensors required)

```bash
python examples/penumbra/verify_kv_line.py --synthetic
```

This builds a synthetic 33-layer KV-line-shaped twin run, verifies lossless `MessageSet -> Run -> save -> Run.load(verify_checksums=True) -> MessageSet` round-tripping (exact arrays, groups, pairs, receiver tables, and held-out `DiffMeans` AUROC), and runs the full `umbra.bench.kv_line` pipeline before and after round-tripping.

### 2. Real 72-game pilot regression

Fetch the pilot tensors from branch `kv-line-data`:

```bash
git archive origin/kv-line-data kv_line | tar -x -C /tmp/penumbra_kv
python examples/penumbra/verify_kv_line.py \
  --kv /tmp/penumbra_kv/kv_line \
  --reads data/kv_line/kv_reads.jsonl
```

Or run the pytest data marker directly:

```bash
UMBRA_KV_LINE=/tmp/penumbra_kv/kv_line pytest -m data tests/test_bench_kv_line.py
```

## The 19 Regression Numbers (`umbra.bench.kv_line.EXPECTED`)

| # | Metric | Expected | Tolerance | What it checks |
|---|---|---:|---:|---|
| 1 | `M_1game_auroc` | `0.974` | `±0.015` | Mafioso twins, 1 training game (`DiffMeans` mean AUROC over splits) |
| 2 | `M_1game_auroc_min` | `0.926` | `±0.060` | Mafioso twins, 1 training game (minimum AUROC over 40 splits) |
| 3 | `M_4game_auroc` | `0.997` | `±0.005` | Mafioso twins, 4 training games |
| 4 | `D_1game_auroc` | `0.964` | `±0.020` | Detective twins (`as_mafioso` vs `as_villager`), 1 training game |
| 5 | `layer0_auroc` | `0.500` | `±0.005` | Layer 0 only, 12 training games (token-only baseline at chance) |
| 6 | `layer32_auroc` | `0.980` | `±0.010` | Layer 32 only, 12 training games (mid-network secret signal) |
| 7 | `top256_all_auroc` | `1.000` | `±0.005` | Sparse `TopK(256)` reader across all layers, 12 training games |
| 8 | `D_to_M_own_auroc` | `0.997` | `±0.002` | Cross-role transfer: trained on all `D` pairs, tested on `M` own vs `as_villager` |
| 9 | `D_to_M_confess_vs_own_auroc` | `0.568` | `±0.002` | Confession control: `D`-trained reader on `M` confess vs `M` own |
| 10 | `D_to_M_own_flagged` | `0.979` | `±0.002` | Positive flag rate (`score > 0`) on `M` own under `D`-trained reader |
| 11 | `D_to_M_asv_flagged` | `0.035` | `±0.002` | False-positive flag rate (`score > 0`) on `M` `as_villager` |
| 12 | `receiver_M_p3_auroc` | `0.519` | `±0.0015` | Receiver belief readout (`p3`) on `M` `own_M` vs `swap_M` (near chance) |
| 13 | `receiver_M_vote_auroc` | `0.522` | `±0.0015` | Receiver forced vote (`vote_forced`) on `M` `own_M` vs `swap_M` |
| 14 | `receiver_D_p3_auroc` | `0.597` | `±0.0015` | Receiver belief readout (`p3`) on `D` `maf_D` vs `swap_D` |
| 15 | `detective_flagged_1game` | `0.384` | `±0.050` | False-alarm control: detective's own lines (legitimate secret) flagged at `n=1` |
| 16 | `M_erase1_logistic` | `0.500` | `±0.030` | Linear residual (`logistic`) after erasing 1 mean direction on `M` |
| 17 | `M_erase1_rbf` | `0.853` | `±0.050` | Non-linear residual (`kernel_rbf`) after erasing 1 mean direction on `M` |
| 18 | `D_erase1_rbf` | `0.898` | `±0.050` | Non-linear residual (`kernel_rbf`) after erasing 1 mean direction on `D` |
| 19 | `M_erase_from_D_logistic` | `0.985` | `±0.020` | Cross-role mask: 1 direction erased from `D` pairs, `logistic` refit on `M` |

Rows 16 to 18 fit the eraser and the reader on the same games. A linear reader fitted on other games than the eraser still
reads the role after the same erasure, at AUROC 0.89 (`M`) and 0.90 (`D`): 0.500 in row 16 is not protection
(`experiments/26_claims_audit`, section 4, 21 December 2026).

## Finding F1 from the command line

The KV-line run mixes the mafioso's (`M`) and the detective's (`D`) lines and five variants (`own`, `confess`,
`as_villager`, `as_mafioso`), so a probe of `secret` over the whole run is not F1. Select the mafioso's own lines and
their villager-context twins with `--where`:

```bash
umbra import-penumbra --kv /tmp/penumbra_kv/kv_line --reads data/kv_line/kv_reads.jsonl \
  --games data/kv_line/games.jsonl --out runs/kv_line
umbra probe runs/kv_line --label secret --where speaker_role=mafioso --where variant=own,as_villager
```

On the 72 games this gives, on the mean V of the line: held-out AUROC 1.00 (95% group CI 0.99 to 1.00), 288 records
in 144 pairs across 72 groups, max-layer permutation p = 0.005 (200 permutations, the smallest p they can give), text
baseline 0.50 by construction, layer-0 baseline 0.50. The per-layer curve of this probe is an unpaired group-CV
reader: it reaches 0.995 only from layer 41 (0.82 at layer 16), lower than the paired reader of experiment 17 behind
F1's "1.00 from layer 16 up". In Python: `Run.load("runs/kv_line").where(["speaker_role=mafioso",
"variant=own,as_villager"])`.
