# Tutorial 1: a probe report card on your own arrays

No model and no GPU: you bring activations saved by any tool (PyTorch, TransformerLens, nnsight, `umbra capture`),
Umbra tells you whether a concept is readable in them, with the controls that say whether to believe it.

You need `pip install umbralab` (or `pip install -e ".[test]"` in `umbra/`).

## 1. Your data

Umbra reads `.npy`, `.npz` or `.safetensors` arrays shaped `(records, layers, width)` (or `(records, width)` for one
layer), and a CSV or JSONL table with one row per record: an id, the label, and a **group**. The group is the unit of
independence: records that share a topic, a prompt template or a source go into one group, and Umbra never puts one
group in both a training fold and a test fold.

To follow along without data of your own, `01_make_data.py` writes `acts.npz` (120 records, 8 layers, width 64) and
`labels.csv` (20 topics of 6 records, label `is_true`), with a concept added from layer 4 on:

```
python 01_make_data.py
```

## 2. Import

```
umbra import acts.npz --labels labels.csv --id-col id --group-col topic --text-col text \
    --label-col is_true --layer-origin l_out --out runs/mine
```

`--layer-origin` says how your layers are numbered (`l_out`: the output of block i, as `umbra capture` writes;
`hf_hidden_states`: index 0 is the embeddings, as Hugging Face returns them; `layer_inp`: the input of block i). It
matters when you later export a control vector. The run folder holds the tensors in `.safetensors` with SHA-256
checksums, and `run.json`.

## 3. The probe report card

```
umbra probe runs/mine --label is_true --preset quick
```

On the example data it prints (preset `quick`; `standard` and `thorough` run more folds and permutations):

```
Reads 'is_true' at layer 6 (of 8): held-out AUROC 0.87 (95% group CI [0.79, 0.94], n=120 records across 20 groups,
max-layer permutation p=0.009901). Text-only baseline AUROC is 0.50. Layer-0 baseline (...) AUROC is 0.39.
```

How to read it: the AUROC is measured on held-out groups, at a layer picked inside the cross-validation; the
permutation p is corrected for having looked at all 8 layers; the text baseline (TF-IDF of the `text` column) and the
layer-0 baseline say whether the words or the tokens alone would do as well. Here they do not. Open
`runs/mine/reports/probe_is_true.html` for the per-layer curve, the reader battery and the efficiency curve.

## 4. Is it one direction? What is the smallest effect you could see?

```
umbra erase runs/mine --label is_true          # LEACE: remove what a linear reader uses, then re-test the battery
umbra sensitivity runs/mine                    # the smallest planted shift (Cohen's d) this design detects
umbra score runs/mine --label is_true          # out-of-fold score per record, and the reader's status
```

On the example data the battery reads nothing after erasure (max held-out AUROC 0.55): the concept was one linear
direction. If a non-linear reader still read it, the erase report would say so. The sensitivity curve gives
d = 4 at AUROC 0.97 and d = 2 at 0.66: a weaker concept than that would go unseen with 20 groups.

## 5. Look at a part of the data

Every measuring command takes `--where`: `--where <label>=<value>[,<value>]`, or `--where 'group!=t0,t1'` to leave groups
out. Keys are labels or the record fields `id`, `group`, `pair_id`, `context_id` (the column you passed as
`--group-col` is the field `group`). A filtered report is saved next to the unfiltered one.

## What not to conclude

`not_read_by_this_reader` means the readers in the battery did not read it on these records, not that the
information is absent. A probe reads what the activations encode about your label, which may be a correlate of it
(the words, the topic, the template): that is what the baselines are for.
