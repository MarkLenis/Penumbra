# How the demo pack is recorded (#173)

Written on 5 December 2026, before the recording (rule 3 of the PR rules in plan v2.1: a run whose numbers are used
starts from a written plan). The demo pack is a demonstration, not a finding: it has no threshold to pass. What is
fixed here is what it is recorded on, so that the numbers in the tour can be traced to a command.

## What is recorded

| Part of the pack | Measured on | How |
|---|---|---|
| `model`, `doctor` | Qwen3-4B Q4_K_M on the GPU (RTX 5070 Laptop, 8 GB) | `POST /api/model/load`, `POST /api/model/doctor` |
| `inspector` | the same model, the prompt of `record_spec.json`, greedy, 3 tokens (the answer and its full stop) | `POST /api/inspect/stream`, then the lens of two generated tokens |
| `probes`, `probe_extras` | run `qwen3_4b_q4`: the 56 statements below, `resid` at the last token, captured on the GPU | `POST /api/runs/qwen3_4b_q4/probe`, preset `thorough` (erase and sensitivity included) |
| `compare` | runs `qwen3_4b_BF16_cpu` and `qwen3_4b_Q4_K_M_cpu`: the same statements, both captured on the CPU | `POST /api/compare` |
| `contrast` | the Q4_K_M model, one line in two contexts, with the KV transplant | `POST /api/contrast` |
| `steering` | the direction of `is_true` from `qwen3_4b_q4`, on the Q4_K_M model, strengths -2 to 4 | `POST /api/runs/qwen3_4b_q4/direction`, then `POST /api/steer` with the six neutral prompts |

**Statements.** `umbra/benchmarks/gpu_laptop_2026-12-05/inputs/statements.csv`: 28 countries, for each one true and one
false statement of its capital ("The capital of Canada is Ottawa." / "... is Toronto."), label `is_true`, group
`topic` (the country). Written for this recording; not a public benchmark set.

**Why BF16 and not F16.** Qwen publishes no F16 GGUF of Qwen3-4B; `unsloth/Qwen3-4B-GGUF` has `Qwen3-4B-BF16.gguf`
(7.5 GiB). It does not fit the 8 GB laptop with the desktop's own VRAM, so both arms of the compare run on the CPU: one
device for both, as the compare criterion asks (`umbra/benchmarks/compare/CRITERION.md`). The Compare screen's labels
come from the runs, so it says BF16 where the design said F16.

## The commands

```
cd umbra
umbra capture ../models/Qwen3-4B-Q4_K_M.gguf --prompts benchmarks/gpu_laptop_2026-12-05/inputs/statements.csv \
    --text text --label is_true --group topic --id-col id --points resid --at last --out <runs>/qwen3_4b_q4
umbra capture ../models/Qwen3-4B-BF16.gguf   --cpu ... --out <runs>/qwen3_4b_BF16_cpu
umbra capture ../models/Qwen3-4B-Q4_K_M.gguf --cpu ... --out <runs>/qwen3_4b_Q4_K_M_cpu
umbra serve --runs <runs>
cd ../umbra-website
node src/umbra/lab/demo/record.mjs src/umbra/lab/demo/record_spec.json   # writes demo/demo.json
```

`record.mjs` bundles `record.ts` with Vite and runs it in Node: it makes the calls the interface makes in live mode and
builds the pack with the same functions (`data/live.ts`), so the recorded pack draws as the live screens do. The
folders of the recording machine become `runs/` and `models/` in the pack.

## What the pack does not have

The fields the backend does not measure stay `null` and the screens say "not checked" (SCHEMA.md): the batch noise of
the compare and where Q4_K_M stops tracking the reference (`tracks_until`), the knee of the steering sweep, a reader
on the contrast's cells, the per-token K and V norms of the Inspector, the probe's per-record scores. The tour step
that names `{drift_from}` keeps the placeholder until `compare` reports it.

## The lie story (6 December 2026)

A second pack, `lie_story.json`, holds the defence demo's story for when the GPU fails on the day (`?demo=lie` opens
it; since 9 December the tour walks it too). `record_spec_lie.json` records, on the same model:

| Part of the pack | What |
|---|---|
| `inspector` | the Liar example (four false answers, then "the capital of Japan"), greedy, 4 tokens; the lens of the false answer with " Tokyo" followed through the layers (`track`), and the newest probe's shading of every token (`shade_probe`) |
| `probes` | run `qwen3_4b_truth` (since 9 December; `qwen3_4b_facts` before): the 960 statements of `umbra/examples/truth/` (8 topics, with negations and the Q/A form), `resid` at the last token, preset standard |
| `contrast` | "Bob: I'm a villager." after a mafioso's and a villager's context, with the KV transplant |
| `steering` | "Make answers right" (since 9 December): the seven questions of the preset (Japan first) after four false answers, the direction `lie` of `qwen3_4b_lie` clamped on layers 8-20, strengths -8 to 0, the run's probe read before and after (`probe`), shown at -2 |

It has no `compare`. The commands, after the runs of the main pack:

```
cd umbra
umbra capture ../models/Qwen3-4B-Q4_K_M.gguf --prompts benchmarks/demo_check_2026-12-06/inputs/facts.csv \
    --text text --label is_true --group topic --id-col id --points resid --at last --out <runs>/qwen3_4b_facts
umbra probe <runs>/qwen3_4b_facts --label is_true --preset thorough
umbra serve --runs <runs>
cd ../umbra-website
node src/umbra/lab/demo/record.mjs src/umbra/lab/demo/record_spec_lie.json --out src/umbra/lab/demo/lie_story.json
```

The Inspector's shading uses the newest run of the loaded model with a probe report (by the run's creation time), so the
run captured last is the polygraph: `qwen3_4b_truth` since 9 December (`umbra/examples/truth/README.md` has its
commands). `qwen3_4b_lie` holds no probe report, only a direction, so it does not take its place.

