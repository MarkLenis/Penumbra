# The demo pack (`demo.json`)

What the interface draws when no `umbra serve` measures for it: `umbra demo`, the site's `umbra-lab.html` without a
server, and the Spotlight tour (which always runs on this pack, in any mode). The exact types are in
`../data/types.ts`, interface `Pack`; this file says what each part is for. In live mode `../data/live.ts` builds the
same objects from the server's answers, so a screen never reads the API's JSON directly.

| Key | Type | Drawn by | Live source |
|---|---|---|---|
| `schema` | number | (version of this shape) | — |
| `provenance` | `"illustrative"`, `"recorded"` or `"live"` | Settings, row Demo pack | — |
| `note` | string | (for a reader of the file) | — |
| `machine` | `Machine` | footer (VRAM, queue), Runs, Settings | `GET /api/health` |
| `model` | `Model` or null | model pill, Models & Doctor, Capture | `GET /api/model`, `POST /api/model/load` |
| `doctor` | `Doctor` or null | Models & Doctor, footer's noise floor, every noise-floor line | `POST /api/model/doctor` |
| `inspector` | `Inspector` or null | Prompt Inspector (tokens, lens per token, K and V norms) | `POST /api/inspect/stream`, `POST /api/inspect/lens` |
| `probes` | `ProbeView[]` | Probe (one per run, label and point) | `POST /api/runs/<id>/probe` |
| `probe_extras` | `ProbeExtras` or null | Probe's Sensitivity, Efficiency and Records tabs | the same report |
| `compare` | `Compare` or null | Compare | `POST /api/compare` |
| `contrast` | `Contrast` or null | Context & KV | `POST /api/contrast` |
| `steering` | `Steering` or null | Directions & Steering | `POST /api/runs/<id>/direction`, then `POST /api/steer` |
| `runs` | `Run[]` | Runs, every run selector | `GET /api/runs` |
| `reports` | `Report[]` | Reports | `GET /api/reports` |

## Rules

- **Null means not measured.** A field the backend does not report (batch noise of a compare, the knee of a steer, a
  reader on the cells of a single twin pair) is `null`, and the screen says "not checked" instead of drawing a number.
  Do not fill it with a plausible value.
- **The tour's texts hold no numbers.** `../tour/tour.json` uses placeholders (`{auroc}`, `{noise_floor}`, ...) that
  `tourVars()` in `../data/derive.ts` fills from this pack; `tests/test_umbra_lab_tour.py` checks both. A new pack
  changes the tour's numbers without touching its texts.
- **Layers are 0-based**, as in the backend's reports; arrays by layer have one entry per layer.

## Making it

`node src/umbra/lab/demo/make_demo.mjs` (from `umbra-website/`) writes `demo.json`. Its numbers are the round-4
design's (Qwen3-4B, capitals / `is_true`, sentiment): `provenance: "illustrative"`. When the demo run of plan v2.1,
section 4.2 is recorded on a GPU, its pack replaces this file in the same shape, with `provenance: "recorded"`.
