# Sources

Originals the digests in `umbra/` are built from. All copied unchanged on 16 November 2026; none of them was reviewed
by the team before being copied.

| File | Origin | What it is |
|---|---|---|
| `umbra_plan_2026-11-16.ru.md` | Team shared folder, `paper/umbra_plan_2026-11-16.md` | The Umbra plan (Russian): competitors, lie detection, hiding secrets, architecture, functions, paper venues, every source link. `../PLAN.md` is its English digest |
| `kv_reader_cost_2026-11-16.ru.md` | Team shared folder, `paper/kv_reader_cost_2026-11-16.md` | How cheap a reader of the role in a line's KV cells is, receiver against reader, erasure (Russian). Findings F2–F4 of `../README.md` |
| `kv_reader/` | Team shared folder, `paper/kv_reader/` | The scripts of that note and their output (`results.txt`). Scratch analysis: computed after looking at the data, no plan written first; not pyflakes-clean (unused imports). Kept unchanged so that their numbers stay reproducible |
| `project_explanation_umbra.md` | `Penumbra_Project_Explanation_Final_Dmytro_Yolkin_and_Mark_Lenis.docx` (4 October 2026), team shared folder | The parts of the project explanation about Umbra: the intro paragraph, the outcomes table, section 3 with tables 5 and 6 |

## Running the kv_reader scripts

They need `numpy`, `scipy` and `scikit-learn`, and the KV-line pilot's data from Penumbra:

```
git -C <Penumbra> fetch origin kv-line-data
git -C <Penumbra> archive origin/kv-line-data kv_line | tar -x -C <work>     # <work>/kv_line/tensors/*.npz
cd umbra/sources/kv_reader
KV=<work>/kv_line READS=<Penumbra>/data/kv_line/kv_reads.jsonl python 1_reader_cost.py
```

`load.py` reads both; the other scripts import it, so run them from this folder. `results.txt` is their output.

## Other notes in the team's shared folder (not copied)

- `paper/paper_assessment_2026-11-15.md`: what a paper from Penumbra could claim.
- `paper/new_directions_2026-11-16.md` and `paper/new_directions/reader_gap.py`: "the reader, not the channel"; the
  words-classifier against the villager numbers of F8.
- `paper/hiding_topics_2026-11-16.md`, `paper/blind_courier_2026-11-16.md`: a secret carried by an agent that does not
  use it; the "chain label" function (P2) depends on it.
- `literature/lie-in-thoughts-vs-latent.md`, `literature/new-papers-2026-10.md`: literature reviews.
- `devils-advocate/`: scripts of a recheck of Penumbra's conclusions (16 November); the recheck document itself is
  not in the folder.
