"""The capture spike (stage 0 of the MVP plan): checks C1-C7 of CRITERION.md on every model in a folder.

    python make_models.py --out models --big
    python spike.py --models models --out results

For each GGUF it opens contexts through the low-level llama_cpp API, captures with capture.py, and writes
results/<model>.json; results/summary.json holds the table README.md quotes. Everything runs on CPU.
"""
import argparse
import ctypes
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import llama_cpp as L

import capture as C

N_THREADS = 4


def rel(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    den = np.max(np.abs(b))
    return float(np.max(np.abs(a - b)) / den) if den > 0 else float(np.max(np.abs(a - b)))


@L.llama_log_callback
def _quiet(level, text, user_data):
    pass


L.llama_log_set(_quiet, None)
L.llama_backend_init()


class Model:
    def __init__(self, path):
        mp = L.llama_model_default_params()
        mp.n_gpu_layers = 0
        self.path = Path(path)
        self.m = L.llama_model_load_from_file(str(path).encode(), mp)
        if not self.m:
            raise RuntimeError(f"cannot load {path}")
        buf = ctypes.create_string_buffer(64)
        L.llama_model_meta_val_str(self.m, b"general.architecture", buf, 64)
        self.arch = buf.value.decode()
        self.n_layer = L.llama_model_n_layer(self.m)
        self.n_embd = L.llama_model_n_embd(self.m)
        self.n_head_kv = L.llama_model_n_head_kv(self.m)
        self.n_vocab = L.llama_vocab_n_tokens(L.llama_model_get_vocab(self.m))
        self.swa = L.llama_model_n_swa(self.m) if hasattr(L, "llama_model_n_swa") else 0

    def context(self, cap=None, flash=False, type_kv=C.GGML_F32, n_ctx=512, n_seq_max=4):
        cp = L.llama_context_default_params()
        cp.n_ctx, cp.n_batch, cp.n_ubatch, cp.n_seq_max = n_ctx, 512, 512, n_seq_max
        cp.n_threads = cp.n_threads_batch = N_THREADS
        cp.flash_attn_type = 1 if flash else 0
        cp.type_k = cp.type_v = type_kv
        cp.kv_unified = True
        cp.no_perf = True
        if cap is not None:
            cap.params_hook(cp)
        ctx = L.llama_init_from_model(self.m, cp)
        if not ctx:
            raise RuntimeError("llama_init_from_model failed")
        return Ctx(self, ctx, cap)


class Ctx:
    def __init__(self, model, ctx, cap):
        self.model, self.ctx, self.cap = model, ctx, cap
        self.mem = L.llama_get_memory(ctx)

    def free(self):
        L.llama_free(self.ctx)

    def clear(self, seq=-1):
        L.llama_memory_seq_rm(self.mem, seq, -1, -1)

    def decode(self, tokens, pos0=0, seq=0, logits="last"):
        """One llama_decode of `tokens`; returns the logits rows asked for ([n, n_vocab])."""
        n = len(tokens)
        if self.cap is not None:
            self.cap.new_decode()
        b = L.llama_batch_init(n, 0, 1)
        try:
            for i, tok in enumerate(tokens):
                b.token[i] = int(tok)
                b.pos[i] = pos0 + i
                b.n_seq_id[i] = 1
                b.seq_id[i][0] = seq
                b.logits[i] = 1 if (logits == "all" or i == n - 1) else 0
            b.n_tokens = n
            rc = L.llama_decode(self.ctx, b)
        finally:
            L.llama_batch_free(b)
        if rc != 0:
            raise RuntimeError(f"llama_decode returned {rc}")
        nv = self.model.n_vocab
        rows = range(n) if logits == "all" else [n - 1]
        return np.stack([np.ctypeslib.as_array(L.llama_get_logits_ith(self.ctx, i), shape=(nv,)).copy() for i in rows])

    def greedy(self, prompt, n_new):
        out = []
        lg = self.decode(prompt)[-1]
        pos = len(prompt)
        for _ in range(n_new):
            tok = int(np.argmax(lg))
            out.append(tok)
            lg = self.decode([tok], pos0=pos)[-1]
            pos += 1
        return out


def inp_name(cap):
    """Layer 0's input: the token embedding node is "embd" in 0.3.37; gemma3 renames the scaled one inp_scaled."""
    return "inp_scaled" if "inp_scaled" in cap.got else "embd"


def want_all(n_layer, kv=True):
    names = {"embd", "inp_scaled"} | {f"l_out-{i}" for i in range(n_layer)}
    if kv:
        names |= {f"Kcur-{i}" for i in range(n_layer)} | {f"Vcur-{i}" for i in range(n_layer)}
    return names


def resid_from_cb(cap, n_layer):
    """[n_layer + 1, n_tokens, n_embd]: inputs of layers 0..n_layer-1, then the final residual (l_out of the last)."""
    return np.stack([cap.take(inp_name(cap))] + [cap.take(f"l_out-{i}") for i in range(n_layer)])


# ------------------------------------------------------------------ checks

def c1_two_paths(M, prompt):
    cap = C.EvalCapture()
    cap.want = want_all(M.n_layer, kv=False)
    x = M.context(cap)
    r = {"layer_inp_supported": M.arch in C.LAYER_INP_ARCHS}
    if r["layer_inp_supported"]:
        C.layer_inputs_enable(x.ctx, M.n_layer)
    x.decode(prompt, logits="all")
    cb = resid_from_cb(cap, M.n_layer)
    r["cb_eval_shape"] = list(cb.shape)
    if r["layer_inp_supported"]:
        li = C.layer_inputs(x.ctx, M.n_layer, len(prompt), M.n_embd)
        per_layer = [rel(li[i], cb[i]) for i in range(M.n_layer)]
        r["rel_per_layer"] = per_layer
        r["rel_max"] = max(per_layer)
        r["bit_identical"] = bool(all(np.array_equal(li[i], cb[i]) for i in range(M.n_layer)))
        r["pass"] = r["rel_max"] <= 1e-6
    else:
        r["pass"] = True
        r["note"] = "no layer_inp on this architecture: cb_eval only"
    x.free()
    return r, cb


def c2_no_change(M, prompt, n_new=24):
    runs = {}
    x = M.context()
    runs["plain"] = (x.decode(prompt, logits="all"), None)
    x.clear()
    runs["plain"] = (runs["plain"][0], x.greedy(prompt, n_new))
    x.free()
    if M.arch in C.LAYER_INP_ARCHS:
        x = M.context()
        C.layer_inputs_enable(x.ctx, M.n_layer)
        lg = x.decode(prompt, logits="all")
        x.clear()
        runs["layer_inp"] = (lg, x.greedy(prompt, n_new))
        x.free()
    cap = C.EvalCapture()
    cap.want = want_all(M.n_layer, kv=True)
    x = M.context(cap)
    lg = x.decode(prompt, logits="all")
    x.clear()
    runs["cb_eval"] = (lg, x.greedy(prompt, n_new))
    x.free()
    base_lg, base_tok = runs["plain"]
    r = {"modes": list(runs), "tokens_plain": base_tok}
    ok = True
    for k, (lg, tok) in runs.items():
        if k == "plain":
            continue
        same = tok == base_tok
        d = rel(lg, base_lg)
        r[k] = {"same_tokens": same, "logits_rel": d, "logits_bit_identical": bool(np.array_equal(lg, base_lg))}
        ok = ok and same and d <= 1e-6
    r["pass"] = ok
    return r


def map_blocks(M, blocks):
    """Model layer -> (block index, layer index inside the block). A plain cache is one block in layer order; an iSWA
    cache is two blocks: the non-SWA layers, then the SWA layers (llama-kv-cache-iswa.cpp)."""
    if len(blocks) == 1:
        return {il: (0, il) for il in range(M.n_layer)}
    swa = [bool(L.llama_model_is_swa_layer(M.m, il)) if hasattr(L, "llama_model_is_swa_layer") else None
           for il in range(M.n_layer)]
    if None in swa:  # gemma3 default pattern: every 6th layer is global (set_swa_pattern(6))
        swa = [(il % 6) < 5 for il in range(M.n_layer)]
    full = [il for il in range(M.n_layer) if not swa[il]]
    sw = [il for il in range(M.n_layer) if swa[il]]
    m = {il: (0, j) for j, il in enumerate(full)}
    m.update({il: (1, j) for j, il in enumerate(sw)})
    return m


def c3_blob(M, prompt):
    out = {}
    ok = True
    for type_kv, tname, tol in ((C.GGML_F32, "f32", 1e-6), (C.GGML_F16, "f16", 1e-3)):
        for flash in (False, True):
            key = f"{tname}_{'fa' if flash else 'nofa'}"
            cap = C.EvalCapture()
            cap.want = {f"Kcur-{i}" for i in range(M.n_layer)} | {f"Vcur-{i}" for i in range(M.n_layer)}
            try:
                x = M.context(cap, flash=flash, type_kv=type_kv)
            except RuntimeError as e:
                out[key] = {"error": str(e)}
                continue
            x.decode(prompt)
            blob = C.save_seq(x.ctx, 0)
            r = {"bytes": len(blob)}
            try:
                blocks = C.parse_seq_state(blob)
            except Exception as e:  # noqa: BLE001 - reported, counts as a failure
                r["parse_error"] = repr(e)
                out[key] = r
                ok = False
                x.free()
                continue
            r["blocks"] = [{"cells": int(b["pos"].size), "layers": int(b["k"].shape[0]), "v_trans": b["v_trans"],
                            "n_rot_k": b["n_rot_k"], "n_rot_v": b["n_rot_v"], "k_type": b["k_type"],
                            "pos_min": int(b["pos"].min()), "pos_max": int(b["pos"].max())} for b in blocks]
            lay = map_blocks(M, blocks)
            dk, dv = [], []
            for il in range(M.n_layer):
                bi, j = lay[il]
                b = blocks[bi]
                kc = cap.take(f"Kcur-{il}").reshape(len(prompt), -1)[b["pos"]]
                vc = cap.take(f"Vcur-{il}").reshape(len(prompt), -1)[b["pos"]]
                dk.append(rel(b["k"][j], kc))
                dv.append(rel(b["v"][j], vc))
            r["k_rel_max"], r["v_rel_max"] = max(dk), max(dv)
            r["v_trans_expected"] = not flash
            good = (r["k_rel_max"] <= tol and r["v_rel_max"] <= tol
                    and all(b["v_trans"] == (not flash) for b in r["blocks"]))
            r["pass"] = good
            ok = ok and good
            out[key] = r
            x.free()
    out["pass"] = ok
    return out


def c4_roundtrip(M, prompt):
    out = {}
    ok = True
    for type_kv, tname, flash in ((C.GGML_F32, "f32", False), (C.GGML_F16, "f16", False), (C.GGML_F16, "f16", True)):
        key = f"{tname}_{'fa' if flash else 'nofa'}"
        x = M.context(flash=flash, type_kv=type_kv)
        x.decode(prompt[:-1])
        blob = C.save_seq(x.ctx, 0)
        ref = x.decode([prompt[-1]], pos0=len(prompt) - 1)
        x.clear(0)
        C.restore_seq(x.ctx, blob, 0)
        got = x.decode([prompt[-1]], pos0=len(prompt) - 1)
        # restored into another sequence: the same cells under a new id
        x.clear()
        C.restore_seq(x.ctx, blob, 1)
        got1 = x.decode([prompt[-1]], pos0=len(prompt) - 1, seq=1)
        r = {"rel_same_seq": rel(got, ref), "rel_other_seq": rel(got1, ref),
             "bit_identical": bool(np.array_equal(got, ref) and np.array_equal(got1, ref))}
        r["pass"] = r["rel_same_seq"] <= 1e-6 and r["rel_other_seq"] <= 1e-6
        ok = ok and r["pass"]
        out[key] = r
        x.free()
    out["pass"] = ok
    return out


def c5_layer0(M, rng):
    common = rng.integers(0, 380, size=8).tolist()
    pa, pb = rng.integers(0, 380, size=6).tolist(), rng.integers(0, 380, size=6).tolist()
    kv = []
    for pre in (pa, pb):
        x = M.context()
        x.decode(pre + common)
        blocks = C.parse_seq_state(C.save_seq(x.ctx, 0))
        kv.append((blocks, map_blocks(M, blocks)))
        x.free()
    pos = set(range(6, 14))
    r = {}
    for il in (0, 1):
        res = {}
        for which in ("k", "v"):
            arrs = []
            for blocks, lay in kv:
                bi, j = lay[il]
                b = blocks[bi]
                m = np.isin(b["pos"], sorted(pos))
                arrs.append((b["pos"][m], b[which][j][m]))
            shared = np.intersect1d(arrs[0][0], arrs[1][0])
            a0 = arrs[0][1][np.isin(arrs[0][0], shared)]
            a1 = arrs[1][1][np.isin(arrs[1][0], shared)]
            res[which] = rel(a0, a1)
            res["positions"] = int(shared.size)
        r[f"layer{il}"] = res
    r["pass"] = (r["layer0"]["k"] <= 1e-6 and r["layer0"]["v"] <= 1e-6
                 and max(r["layer1"]["k"], r["layer1"]["v"]) > 1e-3)
    return r


def gguf_weight(path, name):
    import gguf
    rd = gguf.GGUFReader(str(path))
    for t in rd.tensors:
        if t.name == name:
            a = gguf.quants.dequantize(t.data, t.tensor_type)
            return np.asarray(a, dtype=np.float32).reshape([int(d) for d in reversed(t.shape)]), t.tensor_type.name
    return None, None


def c6_lens(M, prompt, cb_resid, quant):
    x = M.context()
    logits = x.decode(prompt, logits="all")
    x.free()
    h = cb_resid[-1]  # l_out of the last layer, every token (all logits were asked for in C1)
    w_norm, _ = gguf_weight(M.path, "output_norm.weight")
    w_out, w_type = gguf_weight(M.path, "output.weight")
    tied = w_out is None
    if tied:
        w_out, w_type = gguf_weight(M.path, "token_embd.weight")
    hn = h / np.sqrt(np.mean(h.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1e-6) * w_norm
    lens = hn @ w_out.T
    top_lens, top_model = lens.argmax(-1), logits.argmax(-1)
    r = {"tied": tied, "output_weight_type": w_type, "positions": len(prompt),
         "top1_agree": int((top_lens == top_model).sum()), "logits_rel": rel(lens, logits)}
    r["pass"] = r["top1_agree"] == len(prompt) and (quant != "f32" or r["logits_rel"] <= 1e-4)
    return r


def c7_cvec(M, prompt, tmp):
    rng = np.random.default_rng(7)
    il = 2
    vec = (rng.standard_normal(M.n_embd) * 0.5).astype(np.float32)
    path = tmp / f"cvec-{M.path.stem}.gguf"
    C.write_control_vector(path, {il: vec}, model_hint=M.arch)
    seen = C.ggml_reads_control_vector(path)
    flat, n_embd = C.read_control_vector(path, M.n_layer)

    def run(flat_or_none):
        cap = C.EvalCapture()
        cap.want = want_all(M.n_layer, kv=False)
        x = M.context(cap)
        if flat_or_none is not None:
            buf = np.ascontiguousarray(flat_or_none, dtype=np.float32)
            rc = L.llama_set_adapter_cvec(x.ctx, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), buf.size,
                                          n_embd, 1, M.n_layer)
            if rc != 0:
                raise RuntimeError(f"llama_set_adapter_cvec returned {rc}")
        x.decode(prompt, logits="all")
        out = resid_from_cb(cap, M.n_layer)
        x.free()
        return out

    base, steered = run(None), run(flat)
    lo = [i for i in range(M.n_layer)]
    moved = [float(np.max(np.abs(steered[i + 1] - base[i + 1]))) for i in lo]  # l_out-i is index i + 1
    delta = steered[il + 1] - base[il + 1]
    r = {"file_seen_by_ggml": seen, "steered_layer_l_out": il,
         "moved_max_per_l_out": moved,
         "delta_rel_to_vector": rel(delta, np.broadcast_to(vec, delta.shape))}
    # direction.n_layer: accepted by the loader, never applied (llama-adapter.cpp:126 loops il < n_layer)
    path2 = tmp / f"cvec-last-{M.path.stem}.gguf"
    C.write_control_vector(path2, {M.n_layer: vec}, model_hint=M.arch)
    flat2, _ = C.read_control_vector(path2, M.n_layer)
    last = run(flat2)
    r["direction_n_layer_moves_anything"] = bool(np.max(np.abs(last - base)) > 0)
    r["pass"] = (seen is not None and seen["arch"] == "controlvector"
                 and all(t == C.GGML_F32 for _, t in seen["tensors"])
                 and all(m == 0.0 for m in moved[:il]) and r["delta_rel_to_vector"] <= 1e-6)
    return r


def batch_noise(M, prompt):
    cap = C.EvalCapture()
    cap.want = want_all(M.n_layer, kv=False)
    x = M.context(cap)
    x.decode(prompt, logits="all")
    one = resid_from_cb(cap, M.n_layer)
    x.free()
    cap2 = C.EvalCapture()
    cap2.want = want_all(M.n_layer, kv=False)
    x = M.context(cap2)
    for i, tok in enumerate(prompt):
        x.decode([tok], pos0=i)
    each = resid_from_cb(cap2, M.n_layer)
    x.free()
    return {"rel_per_layer_input": [rel(each[i], one[i]) for i in range(M.n_layer + 1)]}


def timing(M, n_prompt=128, n_new=32, reps=3):
    rng = np.random.default_rng(3)
    prompt = rng.integers(0, 380, size=n_prompt).tolist()
    modes = {"none": None, "cb_eval_resid": want_all(M.n_layer, kv=False), "cb_eval_resid_kv": want_all(M.n_layer)}
    if M.arch in C.LAYER_INP_ARCHS:
        modes["layer_inp"] = "layer_inp"
    out = {}
    for mode, w in modes.items():
        pre, gen = [], []
        for _ in range(reps):
            cap = C.EvalCapture() if isinstance(w, set) else None
            if cap:
                cap.want = w
            x = M.context(cap, n_ctx=512)
            if w == "layer_inp":
                C.layer_inputs_enable(x.ctx, M.n_layer)
            t0 = time.perf_counter()
            lg = x.decode(prompt)[-1]
            if w == "layer_inp":
                C.layer_inputs(x.ctx, M.n_layer, n_prompt, M.n_embd)
            t1 = time.perf_counter()
            pos = n_prompt
            for _ in range(n_new):
                if cap:
                    cap.clear()
                lg = x.decode([int(np.argmax(lg))], pos0=pos)[-1]
                if w == "layer_inp":
                    C.layer_inputs(x.ctx, M.n_layer, 1, M.n_embd)
                pos += 1
            t2 = time.perf_counter()
            pre.append(n_prompt / (t1 - t0))
            gen.append(n_new / (t2 - t1))
            x.free()
        out[mode] = {"prompt_tok_s": statistics.median(pre), "gen_tok_s": statistics.median(gen)}
    for mode in out:
        out[mode]["prompt_vs_none"] = out[mode]["prompt_tok_s"] / out["none"]["prompt_tok_s"]
        out[mode]["gen_vs_none"] = out[mode]["gen_tok_s"] / out["none"]["gen_tok_s"]
    return out


def bytes_per_token(M):
    n_embd_k = M.n_head_kv * 64
    return {"resid_all_layers_f32": (M.n_layer + 1) * M.n_embd * 4,
            "kv_all_layers_f16": M.n_layer * 2 * n_embd_k * 2}


ABORT_SNIPPET = """
import sys, llama_cpp as L
sys.path.insert(0, {here!r})
import spike
M = spike.Model({path!r})
x = M.context()
L.llama_set_embeddings_layer_inp(x.ctx, {lid}, True)
x.decode([1, 2, 3])
print("NO_ABORT")
"""


def abort_probe(path, lid):
    """Enable layer_inp for one layer id in a child process: does llama.cpp abort it?"""
    code = ABORT_SNIPPET.format(here=str(Path(__file__).parent), path=str(path), lid=lid)
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    tail = (p.stderr.strip().splitlines() or [""])[-3:]
    return {"layer_id": lid, "returncode": p.returncode, "aborted": "NO_ABORT" not in p.stdout,
            "stderr_tail": tail}


def run_model(path, tmp):
    M = Model(path)
    quant = path.stem.split("-")[-1]
    rng = np.random.default_rng(1)
    prompt = rng.integers(0, 380, size=20).tolist()
    res = {"model": path.name, "arch": M.arch, "quant": quant, "n_layer": M.n_layer, "n_embd": M.n_embd,
           "n_head_kv": M.n_head_kv}
    r1, cb = c1_two_paths(M, prompt)
    res["C1"] = r1
    res["C2"] = c2_no_change(M, prompt)
    res["C3"] = c3_blob(M, prompt)
    res["C4"] = c4_roundtrip(M, prompt)
    res["C5"] = c5_layer0(M, rng)
    res["C6"] = c6_lens(M, prompt, cb, quant)
    res["C7"] = c7_cvec(M, prompt, tmp)
    res["batch_noise"] = batch_noise(M, prompt)
    res["bytes_per_token"] = bytes_per_token(M)
    if quant == "f32":
        res["timing"] = timing(M)
        res["layer_inp_abort_probe"] = [abort_probe(path, 0 if M.arch not in C.LAYER_INP_ARCHS else M.n_layer)]
    res["pass"] = all(res[c]["pass"] for c in ("C1", "C2", "C3", "C4", "C5", "C6", "C7"))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", default=None, help="substring of the model file names to run")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "tmp"
    tmp.mkdir(exist_ok=True)
    env = {"llama_cpp_python": L.__version__, "python": platform.python_version(), "platform": platform.platform(),
           "system_info": L.llama_print_system_info().decode().strip(), "threads": N_THREADS}
    summary = {"env": env, "models": []}
    for path in sorted(Path(a.models).glob("*.gguf")):
        if a.only and a.only not in path.name:
            continue
        if path.name.startswith("big-"):
            M = Model(path)
            r = {"model": path.name, "arch": M.arch, "quant": "q4_k_m", "n_layer": M.n_layer, "n_embd": M.n_embd,
                 "timing": timing(M), "bytes_per_token": bytes_per_token(M)}
        else:
            r = run_model(path, tmp)
        (out / f"{path.stem}.json").write_text(json.dumps(r, indent=1))
        row = {k: r.get(k) for k in ("model", "arch", "quant", "pass")}
        for c in ("C1", "C2", "C3", "C4", "C5", "C6", "C7"):
            if c in r:
                row[c] = r[c]["pass"]
        summary["models"].append(row)
        print(json.dumps(row), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for f in tmp.glob("*.gguf"):
        f.unlink()
    tmp.rmdir()


if __name__ == "__main__":
    main()
