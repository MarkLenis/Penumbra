# Tutorial 2: Q4_K_M against F16, and a control vector with its side effects

You capture the same prompts from two quantizations of one model, compare what changed inside, export the concept's
direction as a `.cvec.gguf` that `llama.cpp` reads, and measure what steering with it does to the target and to
neutral prompts.

You need `pip install "umbralab[runtime]"` (llama-cpp-python 0.3.37; on Windows with CUDA, the wheel command in the
README) and two GGUF files of one model, e.g. Qwen3-4B in F16 and Q4_K_M. F16 of a 4B model needs about 8 GB: on an
8 GB laptop run that capture on CPU (`--cpu`, slow) or on a bigger GPU. Every command below was run on tiny
random-weights Qwen3 GGUFs (the spike's `make_models.py`) to check that it works; the numbers it printed there mean
nothing, so none are shown.

## 0. Check the runtime on this machine

```
umbra doctor models/Qwen3-4B-F16.gguf
umbra doctor models/Qwen3-4B-Q4_K_M.gguf
```

Six checks of the capture (the two capture paths agree, capture does not change the output, KV read-back, lens) and
the noise floor of this build, in `max|Δlogits|/std(logits)`. Do not trust a capture whose `doctor` fails.

## 1. Prompts

A CSV with a text column, the label and a group column, e.g. `statements.csv` with columns `text,is_true,topic`, one
true and one false statement per topic. Use at least 20 topics for intervals worth reading.

## 2. Capture both quantizations

```
umbra capture models/Qwen3-4B-F16.gguf    --prompts statements.csv --text text --label is_true --group topic \
    --points resid --at last --out runs/f16
umbra capture models/Qwen3-4B-Q4_K_M.gguf --prompts statements.csv --text text --label is_true --group topic \
    --points resid --at last --out runs/q4
```

`--dry-run` first prints the size the capture will take without loading the model. While `umbra serve` runs, these
commands use its loaded model instead of loading a second copy; `--out` must then be inside its runs folder.

## 3. Compare

```
umbra compare runs/f16 runs/q4 --label is_true
```

Per layer: cosine and relative L2 drift of the residual, probe transfer (fitted on F16, tested on Q4, against fitted
and tested on Q4), the cosine of the two runs' directions. Read the drift against the A/A floor: capture the same
model twice with a different batch split and compare those two runs; drift below that is noise.
`benchmarks/compare/CRITERION.md` is the criterion the team's public benchmark uses.

## 4. Export the direction

```
umbra direction runs/q4 --label is_true --export is_true.cvec.gguf
```

The report gives, per layer, how well the direction separates the classes on held-out groups, and which layers it
recommends. The export follows `llama.cpp`'s numbering: a direction measured at the output of block l is written as
`direction.{l+1}`, the vector `llama.cpp` adds to that same output; the last block's direction is left out, because
`llama.cpp` drops it.

## 5. Steer, and measure the side effects

```
umbra steer models/Qwen3-4B-Q4_K_M.gguf --cvec is_true.cvec.gguf --prompts target.txt --neutral neutral.txt \
    --strength 0,1,2,4 --probe runs/q4 --probe-label is_true
```

For every strength: how often the target prompts' text changes, the KL from the unsteered output, the shift of the
probe's score (fitted on `runs/q4`, read one layer after it), and the same KL on the neutral prompts, with a level
(minimal, moderate, high). A vector that moves the target only as much as it moves the neutral prompts is not doing
what its name says. The same vector also works in `llama.cpp` itself (`--control-vector-scaled is_true.cvec.gguf 2`).
