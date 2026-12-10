"""Re-run the numbers of docs/dev/SPIKE_DECISION.md on one GGUF and write them as JSON (issue #165).

    python spikes/bench_capture.py models/Qwen3-4B-Q4_K_M.gguf --out spike_qwen3-4b.json [--cpu]

Measures, on the machine it runs on: load time and VRAM delta; prompt and generation speed with no
capture, with ``layer_inp`` and with ``cb_eval`` (the slowdown factors of section 3.5 of the plan);
that the two capture paths agree; the noise floor of batch shape in ``max|Δlogits| / std(logits)``
(the unit ``doctor`` and ``contrast`` use); the cold and warm unembed cache; one lazy lens. Prints
the JSON and writes it to ``--out``. Paste it into the PR that updates docs/dev/SPIKE_DECISION.md.
"""
from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np

PROMPT = (
    "The history of the printing press begins in the fifteenth century, when movable type changed how "
    "books were made, sold and read across Europe. Explain in a few sentences why it mattered."
)


def _timed(fn, repeat: int = 3) -> tuple[float, object]:
    best = float("inf")
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def bench(model: str, *, cpu: bool, n_ctx: int, gen_tokens: int, repeat: int) -> dict:
    from umbra.runtime.doctor import measure_noise_floor
    from umbra.runtime.gpu import gpu_info
    from umbra.runtime.llama_py import LlamaPyBackend
    from umbra.view.lens import lens

    out: dict = {"model": str(model), "platform": platform.platform(), "python": platform.python_version()}
    g0 = gpu_info()
    t0 = time.perf_counter()
    be = LlamaPyBackend(model, n_ctx=n_ctx, n_gpu_layers=0 if cpu else -1, flash_attn=False)
    out["load_s"] = time.perf_counter() - t0
    g1 = gpu_info()
    out["gpu"] = g1
    if g0 and g1:
        out["vram_delta_mib"] = float(g1["used_mib"]) - float(g0["used_mib"])
    try:
        info = be.info
        out["info"] = info.to_dict()
        toks = be.tokenize(PROMPT, add_bos=True)
        out["prompt_tokens"] = len(toks)

        # warm-up (first CUDA run JIT-compiles kernels)
        be.forward(toks, points=(), capture_method="none", return_logits=True)

        speeds = {}
        fwd = {}
        for method, points in (("none", ()), ("layer_inp", ("resid",)), ("cb_eval", ("resid",))):
            if method == "layer_inp" and info.arch not in ("qwen3", "llama"):
                continue
            sec, res = _timed(
                lambda: be.forward(toks, points=points, at="last", capture_method=method, return_logits=True),
                repeat,
            )
            fwd[method] = res
            speeds[method] = {"prompt_s": sec, "prompt_tok_s": len(toks) / sec}
        out["prompt"] = speeds
        for method in speeds:
            speeds[method]["slowdown_vs_none"] = speeds[method]["prompt_s"] / speeds["none"]["prompt_s"]

        if "layer_inp" in fwd and "cb_eval" in fwd:
            a = np.asarray(fwd["layer_inp"].resid, dtype=np.float64)
            b = np.asarray(fwd["cb_eval"].resid, dtype=np.float64)
            n = min(a.shape[0], b.shape[0])
            out["layer_inp_vs_cb_eval_max_abs"] = float(np.max(np.abs(a[:n] - b[:n])))
        if "none" in fwd and "cb_eval" in fwd:
            out["determinism_cb_eval_vs_none_max_abs"] = float(
                np.max(np.abs(np.asarray(fwd["none"].logits) - np.asarray(fwd["cb_eval"].logits)))
            )

        gen = {}
        be.generate(toks, max_tokens=4, temperature=0.0)  # warm-up
        for cap in (False, True):
            sec, res = _timed(lambda: be.generate(toks, max_tokens=gen_tokens, temperature=0.0,
                                                  capture_resid=cap), repeat)
            n_new = max(1, len(res.token_ids))
            gen["capture_resid" if cap else "none"] = {"s": sec, "new_tokens": n_new, "tok_s": n_new / sec}
        gen["slowdown_capture_resid"] = gen["capture_resid"]["s"] / gen["none"]["s"]
        out["generate"] = gen

        out["noise_floor"] = measure_noise_floor(be, toks)

        with tempfile.TemporaryDirectory() as cache:
            t0 = time.perf_counter()
            be.get_unembed_matrix(cache_dir=cache)
            cold = time.perf_counter() - t0
            t0 = time.perf_counter()
            be.get_unembed_matrix(cache_dir=cache)
            warm = time.perf_counter() - t0
            t0 = time.perf_counter()
            lr = lens(be, PROMPT, token_index=-1, cache_dir=cache)
            out["unembed"] = {"cold_s": cold, "warm_s": warm}
            out["lens_one_token_s"] = time.perf_counter() - t0
            out["lens_top1_matches_logits"] = lr.get("final_top1_matches_logits") if isinstance(lr, dict) else None
    finally:
        be.close()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model")
    ap.add_argument("--out", default="spike_bench.json")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--n-ctx", type=int, default=2048)
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--repeat", type=int, default=3)
    a = ap.parse_args(argv)
    res = bench(a.model, cpu=a.cpu, n_ctx=a.n_ctx, gen_tokens=a.gen_tokens, repeat=a.repeat)
    text = json.dumps(res, indent=2, default=str)
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
