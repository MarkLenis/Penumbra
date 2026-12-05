# Example reports

What `umbra serve` returns for each kind of report, recorded on the mock model by `make_examples.py`
(no GPU, no download). The web UI's adapter in `umbra-website/src/umbra/lab/` is checked against these
shapes. The numbers come from `MockBackend` and 24 synthetic prompts: they show the fields, not a finding.

| File | Endpoint |
|---|---|
| `health.json` | `GET /api/health` |
| `run_summary.json` | `GET /api/runs/<id>` |
| `doctor.json` | `POST /api/model/doctor` |
| `probe.json` | `POST /api/runs/<id>/probe` (preset quick) |
| `compare.json` | `POST /api/compare` (the same prompts captured in float16 and float32) |
| `direction.json` | `POST /api/runs/<id>/direction` (with a `.cvec.gguf` export) |
| `steer.json` | `POST /api/steer` (with that control vector and a probe read before and after) |
| `contrast.json` | `POST /api/contrast` (with the KV transplant) |
| `lens.json` | `POST /api/inspect/lens` |
| `kv.json` | `POST /api/inspect/kv` |

Regenerate from `umbra/`: `python examples/reports/make_examples.py`. Paths inside the workspace read `<runs>`.
