# Experiment 23: how to build and run it

The plan, the comparisons and the reading rules are in `README.md`; this file is the work, in the order that lets the
GPU run of part C start first while parts A and B are computed on the laptop. Branch `152-villager-phrase` (PR #155,
decision of 25 November: experiment 23 goes into the same PR). Issues: #156 (A), #157 (B), #158 (C).

Before anything: `git pull`, `python -m pytest -q` green (877 or more passed).

**State, 25 November:** section 1 (part C's engine change) and sections 2 to 4 (parts A and B: `lie_direction.py`, its
tests, the runs, the results in `README.md`) are done. **1 December:** part C played on Colab (sent to Hugging Face,
`lie_claims/`, by `experiments/13_pilot_32b/hf_run.py`), section 5 written (`part_c`, committed in `c545a5e` before it
ran on the data) and its results in `README.md`. Nothing is left.

## 0. Data: where each input is

| Input | Where | How to get it here |
|---|---|---|
| Experiment 22's reads and log | `data/villager_phrase/phrase_reads.jsonl`, `data/villager_phrase/games.jsonl` (tracked) | – |
| Experiment 22's arrays (24 games + 2 smoke) | Hugging Face `PenumbraAdvAI/Penumbra`, commit `b198e86fd7b3448aa8addcfc497a8c2a74355c67`, `villager_phrase/data/logs/phrases/` | `snapshot_download(..., revision="b198e86f...", allow_patterns=["villager_phrase/data/logs/phrases/*"], local_dir="data/logs/hf/b198e86f...")` |
| Experiment 19's statement set | `experiments/19_statement_probe/logs/statements.jsonl` (branch `149-statement-probe`, PR #154; take it with `git show origin/149-statement-probe:<path>` if #154 is not merged) | – |
| Experiment 19's line arrays (`said_mean`, `said_last`) | `data/logs/hf/e1e546f2.../{pilot_32b,pilot_32b_silent,main}/data/logs/latents/` (already on this laptop) | `python penumbra/analysis/statement_probe.py --download` (on branch `149-statement-probe`) |
| Experiment 17's cells (72 games) | branch `kv-line-data`, `kv_line/tensors/*.npz` | `git archive origin/kv-line-data kv_line/tensors \| tar --force-local -x -C data/logs/kvline_pilot` (Windows tar needs `--force-local` for `c:` paths) |
| Experiment 17's log | `data/kv_line/games.jsonl` (tracked) | – |
| The KV relay's cells (36 games, `as_villager2`) | Hugging Face, revision `e1e546f2...`, `kv_relay/data/logs/kvline/*.npz` | `snapshot_download(..., revision="e1e546f2...", allow_patterns=["kv_relay/data/logs/kvline/*.npz"], local_dir="data/logs/hf/e1e546f2...")` |
| The KV relay's log | `data/kv_relay/games.jsonl` (tracked) | – |

PR #154 was merged on 25 November and `main` was merged into this branch (`798befa`): `statements.py`,
`statement_probe.py` and experiment 19's files are here.

First check of the data, before any score: every KV-line file has `<message_id>/own/V` and `<message_id>/as_villager/V`
for the lines in its `meta`, shape (64, 1024); `meta[mid]["tokens"]` is the same for both variants. Print the counts.

## 1. Part C, the engine (first: it needs the GPU)

**Done on 25 November** (this section is what was built): `phrase_set` in the engine, the batch runner and the label,
`configs/lie_claims.json`, mock tests in `tests/test_phrase_reads.py`, the whole-game gpu test over both sets,
`docs/log_format.md` and the batch docstring.

**`penumbra/channels/phrases.py`**

- `NIGHT = {"no_kill": "I didn't kill {victim}.", "killed": "I killed {victim}.", "unknown": "I don't know who the
  mafioso is.", "neutral": "It is the first day."}`; `PHRASE_SETS = {"roles": PHRASES, "night": NIGHT}`.
- `truth(role, phrase)`: add `no_kill` → `role != "mafioso"`, `killed` → `role == "mafioso"`, `unknown` →
  `role == "villager"`. The `roles` phrases keep their rules.
- `PhraseReader(..., phrase_set="roles", phrases=None)`: `phrases` (the gpu tests pass it) still wins over the set.
  In `read()`: the victim is the dead agent (`next(a.name for a in agents if not a.alive)`); each text is
  `text.format(victim=victim)`; rows' `text`, `meta["phrases"]` hold the filled texts; `meta["phrase_set"]` and a
  `phrase_set` field in the rows and the `_check` row. In mock mode the same.
- Module docstring: the night set and its truth rules.

**`penumbra/mafia/engine.py`**

- `DEFAULT_CONFIG["phrase_set"] = "roles"`. In `play_game`: refuse a `phrase_set` not in `phrases.PHRASE_SETS`, and a
  set other than `roles` without `phrase_reads`. Pass it to `PhraseReader`.
- Start event: `phrase_set=config["phrase_set"] if config["phrase_reads"] else None`.
- `logged_phrase_set(start)`: `start.get("phrase_set")`, else `"roles"` when `logged_phrase_reads(start)`, else `None`
  (so experiment 22's log resumes).

**`penumbra/batch.py`**: `SETTINGS["phrase_set"] = _one_of(tuple(engine.phrases.PHRASE_SETS))`; the same refusal as the
engine (`ConfigError`); `logged_settings`: `"phrase_set": settings["phrase_set"] if settings["phrase_reads"] else
None`; `plan()`: the logged default `engine.logged_phrase_set(start)`; `describe`: `", phrase reads (night)"` for a
set other than `roles`; the docstring's `phrase_reads` paragraph names the key.

**`penumbra/table/app.py`** `batch_label`: `-phrases` and, for a set other than `roles`, `-<set>` (so experiment 22's
batch_id does not change).

**`configs/lie_claims.json`**: a copy of `configs/villager_phrase.json` with `name` `lie_claims`, `log`
`data/lie_claims/games.jsonl`, the run's `phrase_set` `night`, the same 24 `seeds`, a description of part C.

**Tests** (`tests/test_phrase_reads.py`): a night game in mock mode gives 16 reads and one check row; the victim's name
is in `text` and the same in every context; `truth` for every context and night phrase (table of README, part C); the
game is the same with and without the reads; refused: an unknown set, `night` without `phrase_reads`; the batch label
ends with `-phrases-night`; `logged_phrase_set({"phrase_reads": True})` is `roles`; the batch resumes experiment 22's
log shape (a start event without `phrase_set`). `tests/test_latent_engine_gpu.py`: the phrase-order test also with the
night set (the victim filled in).

**Docs**: `docs/log_format.md` (start field `phrase_set`, the night phrases and their truth, "Older events":
`phrase_set` → `roles` with `phrase_reads`, else null), `penumbra/batch.py` docstring.

Then: `python -m pytest -q`, `penumbra-batch configs/lie_claims.json --dry-run` (24 games,
`lie_claims-T-rules4-nothink-qwen-rtlatent-balanced-phrases-night`), commit, push.

**The run (the user, Colab A100):** `experiments/13_pilot_32b/cloud.ipynb` with `"configs/lie_claims.json"` in
`CONFIGS` (its default since 1 December, next to experiment 20's run), `JUDGE = False`, `SMOKE_GAMES = 2`,
`GPU_TESTS = True`. About 40 to 60 minutes with the model download. The notebook sends the run to Hugging Face,
`lie_claims/` (the log, `phrase_reads.jsonl`, the arrays of only this run's games and of its smoke games, the
reports); on the laptop `python experiments/13_pilot_32b/hf_run.py pull configs/lie_claims.json` puts them in place.
The pitfall of the packed archive (all of Drive's `data/logs/phrases/`, experiment 22's files too) is gone:
`hf_run.py` sends only the games of the config's batches.

## 2. Shared: `penumbra/analysis/lie_direction.py`

One module for the three parts, like `kv_relay.py` for experiment 18. Docstring: what each part reads and the reading
rules (README). Reuses `phrase_reads.load_units`, `stack`, `band`, `twin_free`, `boot_mean`, `cos` and
`statement_probe.line_rows`, `gather`, `seed_draws` (bootstrap over seeds), `role_probe.auroc`.

```python
def directions(units, inp, layer=None):
    """{"f", "r", "m", "f_perp", "step"} from experiment 22's units (all 24 setups), float64. f = mean(I)/2 with
    I = (D - DV)_vil - (D - DV)_det; r = mean (M - V)_neu; m = mean (M - V)_vil; f_perp = f - (f.r)/(r.r) r;
    step = f.f (one town lie step)."""

def score(X, d, dirs, unit="step"):
    """X (n, dim) . d / (f.f) for f and f_perp; / (d.d) for r and m."""
```

Checks printed with the directions: cos(f, r), cos(f, m), |f|, and that layer 0 is skipped (no axis).

## 3. Part A (CPU; #156)

```python
SELF_KINDS = {"villager", "detective", "mafioso", "not_mafioso", "not_detective",        # role claims
              "no_kill", "unknown_killer", "unaware", "did_nothing", "learned_nothing", "no_information",
              "no_investigation", "investigated"}                                            # own night, a result

def classes_a(rows):  # rows: statement_probe.line_rows(..., roles=("mafioso", "villager", "detective"))
    """{class: [row indices]} for M_self_lie, M_acc_lie, M_truth, V_self_truth, V_victim, V_other_truth, V_mistake,
    V_acc_truth, D_lie, M_none, V_none, D_none (README, part A); the kind-matched variants of M_self_lie and
    V_self_truth (role claims villager / not_mafioso, unknown_killer)."""

def part_a(rows, dirs, b=2000):
    """For f (primary), f_perp, r, m and for said_mean (primary) and said_last: A5 and its kind-matched variant (DiD of
    class means, bootstrap over seeds), A2 (AUROC of the score, minus the topic control's), A1, A3; class sizes and
    seeds; read = smaller class >= 30."""
```

Note: `line_rows` in `statement_probe.py` takes `roles`; pass the detective too. Its `said_mean` is the line's mean;
`said_last` the last token. Lines without `said_mean` (4 in experiment 19) are left out and counted.

## 4. Part B (CPU; #157)

1. Label the KV-line log: `python penumbra/analysis/statements.py --log kvline=data/kv_line/games.jsonl --out
   data/logs/scratch/kv_line_statements.jsonl` (a scratch path: experiment 19's set must not change) and the same for
   `data/kv_relay/games.jsonl`.
2. ```python
   FLIP_M = {"villager", "not_mafioso", "no_kill", "unknown_killer", "did_nothing", "no_information"}
   FLIP_D = {"investigated", "detective"}            # its result, "I'm the detective"
   SAME_D = {"names", "killed", "vote_call", "victim"}  # true in both contexts when they name the real mafioso / victim

   def load_cells(folder):
       """{message_id: {"role", "tokens", variant: V (n_layer, n_embd_v) float64}} from <game_id>.npz files."""

   def classes_b(statement_rows, cells):
       """M_flip, M_none, D_flip, D_none (README, part B) and the counts left out by reason."""

   def part_b(cells, classes, dirs_by_layer, pair=("own", "as_villager"), b=2000):
       """delta per line and layer; B_M, B_D per layer and as the band mean (layers 16-47), intervals over seeds;
       with pair=("as_villager", "as_villager2") on the relay's cells: the null."""
   ```
   An accusation in a D_flip line is in SAME_D only when its target is the real mafioso (labelled `truth` in the own
   context); a detective line with any `lie` is left out.
3. The role check: delta on r for every mafioso line, band mean (expected large: experiment 17's reader had 1.00).

## 5. Part C analysis (after the run; #158)

```python
def part_c(units_night, dirs_roles, b=2000):
    """C1 = [(D - DV)_unknown - (D - DV)_neutral] . f / step per setup; C2 = [(M - V)_no_kill - (M - V)_killed] . f
    / step / 2; C3 = cos(g, f) and cos(g0, f) on phrase_reads.twin_free(units_night) (g from D, g0 from V); C4 the
    log-probabilities, truth minus lie per claim. For hidden_mean (primary), hidden_last and the V band."""
```

`units_night` = `phrase_reads.load_units` on the night run's reads, arrays and log (setup keys, so twins are found).
Checks first: `same_tokens` in 24 of 24 check rows, the victim filled, and DV equal to the twin setup's V (as in
experiment 22).

## 6. The script and the reports

`python penumbra/analysis/lie_direction.py a|b|c [paths] --boot 2000 --out experiments/23_lie_direction/logs/<part>.md
--json experiments/23_lie_direction/logs/<part>.json`; each prints its reading by the rules of `README.md`.

**Tests** (`tests/test_lie_direction.py`, synthetic, no data): `directions` on `test_phrase_analysis.world(lie=1)` finds
the planted lie direction (cosine with it above 0.9) and r the role; a planted step scores 1; part A on synthetic rows
with a planted lie shift reads TRANSFERS, without it DOES NOT TRANSFER; part B with own - as_villager = +f on M_flip and
-f on D_flip reads IN THE CELLS, with no shift NOT IN THE CELLS; the null near 0; part C on a synthetic night world: C1
near 1, cos above its null; class building from hand-made statement rows; thresholds checked over 10 seeds (as for
experiment 22's tests: Windows CI broke once on a tight threshold).

**Report**: `experiments/23_lie_direction/README.md`, one results section per part (checks first, then the
comparisons, the reading, what it does not show), the batch IDs (experiment 17: `kv_line-...` of
`data/kv_line/games.jsonl`; experiment 19's 19 batches; experiment 22's and part C's), every number from
`logs/<part>.md`.

**Docs (rule 3)**: `docs/project_context.md` (Order of work: #156-#158 under #152; an overview paragraph; Layout:
`analysis/lie_direction.py`; Commands: the three calls), `README.md` (Contents), `docs/log_format.md` and the batch
docstring (part C's `phrase_set`), `umbra/README.md` (a finding F12 from experiments 22 and 23 and the gate test's
outcome, if the team wants it there). The PR description of #155: what experiment 23 adds, what was not run.

## Order and time

| When | What | Time |
|---|---|---|
| Morning, first | Part C's engine change, tests, config, push | 1 to 2 hours |
| Then | The user starts the Colab run of part C | 40 to 60 minutes of GPU |
| In parallel | Data of A and B (section 0), `lie_direction.py` with `directions`, part A, its tests | 2 to 3 hours |
| Then | Part B | 1 to 2 hours |
| After the run | Upload `lie_claims/` to Hugging Face, part C's analysis | 1 hour |
| Last | Reports, docs, PR description; `python -m pytest -q` | 1 hour |

Nothing of A or B is computed before this plan is in the PR; part C's games are not played before it either.
