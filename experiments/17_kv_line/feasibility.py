"""Can llama.cpp (as bundled with llama-cpp-python 0.3.16) move the KV cells of a spoken line from a speaker's context
into a listener's, correctly? Checks E1-E7 of experiments/17_kv_line/FEASIBILITY.md, with PASS/FAIL lines and the
max-abs logit differences.

    python experiments/17_kv_line/make_tiny_gguf.py                   # random Qwen3-like model (no download)
    python experiments/17_kv_line/feasibility.py --model data/logs/kv_line/tiny-qwen3.gguf
    python experiments/17_kv_line/feasibility.py --model models/Qwen3-32B-Q4_K_M.gguf --gpu   # later, on the GPU

Everything runs on token ids drawn at random from the vocabulary (no text, no chat template), in one llama.cpp
context made like LatentEngine's (kv_unified, f16 KV, no flash attention, n_batch 512) but with more sequences.
Logits are compared after the same chunking of the decodes, so "identical" means bit-identical. "rel" is the max
abs difference divided by the standard deviation of the reference logits.
"""
import argparse
import ctypes
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repo root
from penumbra.channels import kvcells as kc  # noqa: E402  (the primitives, moved into the package)

LOG = []
RESULTS = []
FLOOR = {}  # noise floors measured in E0, used as tolerances where cells or positions differ


def say(*a):
    print(*a, flush=True)


def verdict(name, ok, detail=""):
    RESULTS.append((name, ok))
    say(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def diff(a, b):
    d = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    return d, d / (float(np.std(b)) + 1e-12)


def fmt(a, b):
    d, r = diff(a, b)
    return f"max|d| {d:.3g}, rel {r:.3g}, argmax {int(np.argmax(a))} vs {int(np.argmax(b))}"


class Run:
    def __init__(self, model, n_ctx, n_seq_max, gpu, threads, flash_attn=False):
        import llama_cpp as L

        self.L = L
        self._cb = L.llama_log_callback(self._log)  # kept alive on the object
        L.llama_log_set(self._cb, ctypes.c_void_p(0))
        L.llama_backend_init()
        mp = L.llama_model_default_params()
        mp.n_gpu_layers = 2**31 - 1 if gpu else 0  # every layer, as llama-cpp-python does for -1
        self.model = L.llama_model_load_from_file(str(model).encode(), mp)
        if not self.model:
            raise SystemExit(f"could not load {model}")
        self.vocab = L.llama_model_get_vocab(self.model)
        self.n_vocab = L.llama_vocab_n_tokens(self.vocab)
        self.n_layer = L.llama_model_n_layer(self.model)
        self.n_embd = L.llama_model_n_embd(self.model)
        self.n_head = L.llama_model_n_head(self.model)
        self.n_head_kv = L.llama_model_n_head_kv(self.model)
        self.threads = threads
        self.flash_attn = flash_attn
        self.ctx = self.new_ctx(n_ctx, n_seq_max)

    def _log(self, level, text, user_data):
        LOG.append(text.decode("utf-8", "replace") if text else "")

    def new_ctx(self, n_ctx, n_seq_max):
        L = self.L
        p = L.llama_context_default_params()
        p.n_ctx, p.n_batch, p.n_ubatch, p.n_seq_max, p.kv_unified = n_ctx, 512, 512, n_seq_max, True
        p.embeddings, p.pooling_type = False, L.LLAMA_POOLING_TYPE_NONE
        p.n_threads = p.n_threads_batch = self.threads
        p.flash_attn = self.flash_attn
        ctx = L.llama_init_from_model(self.model, p)
        if not ctx:
            raise SystemExit("could not create the context")
        return ctx

    # shorthands on the main context
    def dec(self, seq, pos0, toks, logits=True, ctx=None):
        return kc.decode(self.L, ctx or self.ctx, seq, pos0, tokens=toks, logits_last=logits)

    def rng(self, seq, ctx=None):
        return kc.pos_range(self.L, ctx or self.ctx, seq)

    def clear_all(self, ctx=None):
        self.L.llama_memory_clear(self.L.llama_get_memory(ctx or self.ctx), True)

    def clear(self, seq, ctx=None):
        kc.clear(self.L, ctx or self.ctx, seq)

    def raw_state(self, seq):
        """llama_state_seq_get_data without the update save() does (to see a pending K-shift)."""
        L = self.L
        n = L.llama_state_seq_get_size(self.ctx, seq)
        buf = (ctypes.c_uint8 * n)()
        L.llama_state_seq_get_data(self.ctx, buf, n, seq)
        return bytes(buf)


def toks(rng, n, n_vocab):
    hi = max(16, n_vocab - 16)  # keep away from the control tokens at the end of small vocabularies
    return [int(t) for t in rng.integers(0, hi, n)]


# ---------------------------------------------------------------------------------------------------------------
def e1(R, A, B, C):
    say("\nE1 identity transplant: park B's cells, wipe seq 0, decode A again, put B back, decode C")
    a, b = len(A), len(B)
    R.clear_all()
    R.dec(0, 0, A, False)
    R.dec(0, a, B, False)
    ref = R.dec(0, a + b, C)
    R.clear_all()
    ref_one = R.dec(0, 0, A + B + C)
    say(f"  reference in 3 decodes vs in 1 decode (kernel noise from batch shapes): {fmt(ref_one, ref)}")

    R.clear_all()
    R.dec(0, 0, A, False)
    R.dec(0, a, B, False)
    rng = kc.park(R.L, R.ctx, 0, a, a + b, 5)
    R.clear(0)
    after_rm = R.rng(5), R.rng(0)
    R.dec(0, 0, A, False)
    end = kc.place(R.L, R.ctx, 5, 0)
    out = R.dec(0, end, C)
    d, _ = diff(out, ref)
    say(f"  parked range {rng}; after clearing seq 0: park {after_rm[0]}, seq 0 {after_rm[1]}")
    verdict("E1 transplant == reference", d == 0.0 and np.isfinite(out).all(), fmt(out, ref))
    return ref


def e0(R, rng, A, B, C):
    """The noise floor: the same tokens computed in ways that are equal in exact arithmetic. On CUDA with quantized
    weights the activations are quantized to 8 bits before each weight matmul (MMVQ up to 8 tokens a batch, MMQ above,
    ggml-cuda.cu), so any perturbation, even one rounding, can flip quantization steps and grow over the layers."""
    say("\nE0 noise floor: equal-in-exact-arithmetic computations, no transplant (informational)")
    a, b = len(A), len(B)
    T = toks(rng, 105, R.n_vocab)

    def splits(sizes, pos0=0, toks_=T):
        R.clear_all()
        p, out = pos0, None
        for k, n in enumerate(sizes):
            last = k == len(sizes) - 1
            out = R.dec(0, p, toks_[p - pos0:p - pos0 + n], last)
            p += n
        return out

    one = splits([105])
    res = {"one batch": one}
    for name, sizes in (("64+33+8", [64, 33, 8]), ("chunks of 8", [8] * 13 + [1]), ("chunks of 33", [33, 33, 33, 6]),
                        ("chunks of 64", [64, 41]), ("token by token", [1] * 105)):
        res[name] = splits(sizes)
    say(f"  determinism, one batch twice: {fmt(splits([105]), one)}")
    for name, v in res.items():
        if name != "one batch":
            say(f"  105 tokens, {name:15s} vs one batch: {fmt(v, one)}")
    say("  where the kernels switch: 64-token prefix, then n tokens in one batch, then 1 token; vs the n tokens one by one")
    row = []
    for n in (1, 2, 4, 7, 8, 9, 10, 16, 32):
        x = splits([64, n, 1])
        y = splits([64] + [1] * n + [1])
        row.append(f"n={n}: {diff(x, y)[1]:.3g}")
    say("    rel " + ", ".join(row))
    # cache layout, identical batch shapes: A, B, C after 600 cells of another sequence
    R.clear_all()
    R.dec(0, 0, A, False)
    R.dec(0, a, B, False)
    plain = R.dec(0, a + b, C)
    R.clear_all()
    R.dec(9, 0, toks(rng, 600, R.n_vocab), False)
    R.dec(0, 0, A, False)
    R.dec(0, a, B, False)
    after = R.dec(0, a + b, C)
    layout = diff(after, plain)[1]
    say(f"  A,B,C (same batches) after 600 cells of another sequence vs alone: {fmt(after, plain)}")
    # positions: A,B,C at +300 instead of 0 (RoPE is relative: equal in exact arithmetic)
    R.clear_all()
    R.dec(0, 300, A, False)
    R.dec(0, 300 + a, B, False)
    moved = R.dec(0, 300 + a + b, C)
    position = diff(moved, plain)[1]
    say(f"  A,B,C (same batches) at positions +300 vs 0: {fmt(moved, plain)}")
    R.clear_all()
    FLOOR.update(layout=layout, position=position, splits=diff(res["64+33+8"], one)[1])
    say(f"  floors used below: layout {layout:.3g}, position {position:.3g}")


def e2(R, A, B, C, deltas):
    say("\nE2 position shift: compute A,B at other positions in a spare sequence, seq_add, copy, decode C")
    L = R.L
    a = len(A)
    say(f"  llama_memory_can_shift: {L.llama_memory_can_shift(L.llama_get_memory(R.ctx))}")
    say("  the reference is the same procedure with shift 0 (A,B decoded where they end up): same batches, same cells")

    def proc(q, src, update=True):
        """A,B in seq 3 from position src, A dropped, B moved by q - src; then A at q in seq 0, B placed, C."""
        R.clear_all()
        R.dec(3, src, A, False)
        R.dec(3, src + a, B, False)
        L.llama_memory_seq_rm(L.llama_get_memory(R.ctx), 3, src, src + a)  # keep only B
        raw0 = R.raw_state(3)
        L.llama_memory_seq_add(L.llama_get_memory(R.ctx), 3, -1, -1, q - src)
        raw_pending = R.raw_state(3)
        if update:
            L.llama_kv_self_update(R.ctx)
        kv = kc.parse_state(R.raw_state(3)) if update else None
        R.dec(0, q, A, False)
        end = kc.place(L, R.ctx, 3, 0)
        out = R.dec(0, end, C)
        return out, kv, kc.parse_state(raw0)["k"], kc.parse_state(raw_pending)["k"]

    worst, worst_k = 0.0, 0.0
    tol = max(1e-2, 1.5 * FLOOR.get("position", 0.0))
    for delta in deltas:
        q = 0 if delta > 0 else -delta
        ref, kv_ref, _, _ = proc(q, q)
        out, kv, k0, kp = proc(q, q + delta)
        r = diff(out, ref)[1]
        worst = max(worst, r)
        k0rel = float(np.max(np.abs(kv["k"][0] - kv_ref["k"][0])) / np.max(np.abs(kv_ref["k"][0])))
        krel = float(np.max(np.abs(kv["k"] - kv_ref["k"])) / np.max(np.abs(kv_ref["k"])))
        v0same = np.array_equal(kv["v"][0], kv_ref["v"][0])
        worst_k = max(worst_k, k0rel)
        say(f"  delta {delta:+6d}: K before the update == K before the shift: {np.array_equal(kp, k0)}; "
            f"layer-0 K vs computed in place: rel {k0rel:.3g} (all layers {krel:.3g}), layer-0 V identical: {v0same}; "
            f"logits: {fmt(out, ref)}")
        verdict(f"E2 shift {delta:+d}: layer-0 K re-rotated to f16 precision (rel < 2e-3), logits within the "
                f"position floor (rel < {tol:.3g}), same argmax",
                k0rel < 2e-3 and r < tol and int(np.argmax(out)) == int(np.argmax(ref)) and np.isfinite(out).all())
    delta = deltas[-1]
    q = 0 if delta > 0 else -delta
    ref, _, _, _ = proc(q, q)
    out2, _, _, _ = proc(q, q + delta, update=False)  # the decode of A applies the pending K-shift
    verdict("E2 shift applied by the next llama_decode (no explicit update)", diff(out2, ref)[1] < tol,
            fmt(out2, ref))
    say(f"  E2 summary: worst layer-0 K rel {worst_k:.3g}, worst logits rel {worst:.3g} "
        f"(position floor {FLOOR.get('position', float('nan')):.3g})")
    return worst


def e3(R, rng, A, B, C, X):
    say("\nE3 the real case: B after a longer speaker prompt X, shifted into the slot after A")
    L = R.L
    a, b, x = len(A), len(B), len(X)
    R.clear_all()
    # neutral reference: plain text A B C
    R.dec(0, 0, A, False)
    R.dec(0, a, B, False)
    neutral = R.dec(0, a + b, C)
    R.clear_all()
    # speaker context in seq 1: X then B at [x, x+b)
    R.dec(1, 0, X, False)
    R.dec(1, x, B, False)
    kc.park(L, R.ctx, 1, x, x + b, 4)
    R.clear(1)
    kc.shift(L, R.ctx, 4, a - x)
    say(f"  B computed at [{x}, {x + b}), parked and shifted once to {R.rng(4)}")

    def own():
        R.clear(0)
        R.dec(0, 0, A, False)
        end = kc.place(L, R.ctx, 4, 0)
        return R.dec(0, end, C)

    def neu():
        R.clear(0)
        R.dec(0, 0, A, False)
        R.dec(0, a, B, False)
        return R.dec(0, a + b, C)

    o1 = own()
    n1 = neu()
    o2 = own()
    d, r = diff(o1, neutral)
    say(f"  own vs neutral: {fmt(o1, neutral)}")
    verdict("E3 own is finite and differs from neutral", np.isfinite(o1).all() and d > 0, f"rel {r:.3g}")
    n2 = neu()
    say(f"  neutral rebuilt next to the parked cells vs plain (other cells, same batches; layout floor "
        f"{FLOOR.get('layout', float('nan')):.3g}): {fmt(n1, neutral)}")
    verdict("E3 neutral built twice next to the parked cells is identical", diff(n2, n1)[0] == 0.0, fmt(n2, n1))
    verdict("E3 own, neutral, own: both owns identical", diff(o2, o1)[0] == 0.0, fmt(o2, o1))

    # the parked cell is shared: a shift moves it for every sequence that holds it
    R.clear(0)
    L.llama_memory_seq_cp(L.llama_get_memory(R.ctx), 4, 0, -1, -1)  # seq 0 holds the parked cells too
    before = R.rng(0)
    kc.shift(L, R.ctx, 4, 7)
    after = R.rng(0)
    kc.shift(L, R.ctx, 4, -7)
    R.clear(0)
    say(f"  GOTCHA: shifting the park sequence while seq 0 holds the cells moves them in seq 0 too: "
        f"seq 0 {before} -> {after}")
    o3 = own()
    say(f"  drift after a +7/-7 round trip of the shared cells (two K re-rotations, f16): {fmt(o3, o1)}")
    # repeated round trips: how the f16 rounding accumulates
    for k in range(10):
        R.clear(0)
        kc.shift(L, R.ctx, 4, 113)
        kc.shift(L, R.ctx, 4, -113)
    o4 = own()
    say(f"  after 10 more +113/-113 round trips: {fmt(o4, o1)}")
    tol = max(1e-2, 1.5 * FLOOR.get("position", 0.0))
    verdict(f"E3 round-trip drift within the position floor (rel < {tol:.3g})", diff(o4, o1)[1] < tol,
            f"rel {diff(o4, o1)[1]:.3g}")
    return diff(o1, neutral)


def e3b(R, rng, n_vocab):
    say("\nE3b a whole voter context: [anchor][h1][line1][h2][line2][h3][line3][voter prompt], variants of own/"
        "neutral/swap from the same parked cells")
    L = R.L
    anchor, hdr, voter = toks(rng, 10, n_vocab), [toks(rng, 5, n_vocab) for _ in range(3)], toks(rng, 12, n_vocab)
    lines = [toks(rng, n, n_vocab) for n in (15, 22, 9)]
    sp = [toks(rng, n, n_vocab) for n in (30, 45, 25)]        # speaker prompts (own)
    sw = [toks(rng, n, n_vocab) for n in (38, 20, 50)]        # other speaker prompts (swap)
    # slots: the same in every variant, because own/neutral/swap blocks have the same tokens
    slots, p = [], len(anchor)
    for k in range(3):
        p += len(hdr[k])
        slots.append(p)
        p += len(lines[k])
    R.clear_all()
    park = {}
    for k in range(3):
        for kind, prompts, seq in (("O", sp, 2 + k), ("S", sw, 5 + k)):
            pr = prompts[k]
            R.dec(9, 0, pr, False)
            R.dec(9, len(pr), lines[k], False)
            kc.park(L, R.ctx, 9, len(pr), len(pr) + len(lines[k]), seq)
            R.clear(9)
            kc.shift(L, R.ctx, seq, slots[k] - len(pr))
            park[(kind, k)] = seq

    def build(variant):
        R.clear(0)
        R.dec(0, 0, anchor, False)
        pos = len(anchor)
        for k, kind in enumerate(variant):
            R.dec(0, pos, hdr[k], False)
            pos += len(hdr[k])
            if kind == "N":
                R.dec(0, pos, lines[k], False)
                pos += len(lines[k])
            else:
                pos = kc.place(L, R.ctx, park[(kind, k)], 0)
        return R.dec(0, pos, voter)

    # plain text reference, decoded with the same chunks, on a cache with nothing parked (other cells: informational)
    snap = {s: kc.save(L, R.ctx, s) for s in park.values()}
    R.clear_all()
    plain = build("NNN")
    for s, blob in snap.items():
        kc.restore(L, R.ctx, blob, s)
    t0 = time.perf_counter()
    out = {v: build(v) for v in ("NNN", "OOO", "ONS", "SSS", "NON")}
    dt = (time.perf_counter() - t0) / 5
    ooo_again = build("OOO")
    nnn_again = build("NNN")
    say(f"  NNN next to 6 parked lines vs plain text on an empty cache (other cells; layout floor "
        f"{FLOOR.get('layout', float('nan')):.3g}): {fmt(out['NNN'], plain)}")
    verdict("E3b NNN built again after other variants is identical", diff(nnn_again, out["NNN"])[0] == 0.0)
    verdict("E3b OOO built again after other variants is identical", diff(ooo_again, out["OOO"])[0] == 0.0)
    for v in ("OOO", "ONS", "SSS", "NON"):
        say(f"  {v} vs NNN: {fmt(out[v], out['NNN'])}")
    say(f"  OOO vs SSS: {fmt(out['OOO'], out['SSS'])}")
    verdict("E3b every variant finite and different from NNN",
            all(np.isfinite(out[v]).all() and diff(out[v], out["NNN"])[0] > 0 for v in ("OOO", "ONS", "SSS", "NON")))
    say(f"  {dt * 1000:.1f} ms per voter context on this model")


def e4(R, A, B, C):
    say("\nE4 position rules")
    L = R.L
    a, b = len(A), len(B)
    mem = L.llama_get_memory(R.ctx)

    def try_dec(seq, pos0, tk):
        n0 = len(LOG)
        try:
            R.dec(seq, pos0, tk, False)
            return True, ""
        except RuntimeError:
            msg = " ".join(s.strip() for s in LOG[n0:] if s.strip())
            return False, msg

    R.clear_all()
    R.dec(0, 0, A, False)
    ok, msg = try_dec(0, a + 3, C)
    say(f"  decode with a gap (seq 0 ends at {a - 1}, batch starts at {a + 3}): accepted={ok}")
    say(f"    log: {msg[:300]}")
    verdict("E4a a batch that leaves a gap is refused", not ok)
    ok, _ = try_dec(0, a - 2, C)
    verdict("E4a a batch that starts inside the sequence (overlap) is refused", not ok)

    # cells copied in ABOVE the current end, then the lower positions: refused
    R.clear_all()
    R.dec(7, 0, A, False)
    R.dec(7, a, B, False)
    kc.park(L, R.ctx, 7, a, a + b, 5)
    R.clear(7)
    kc.shift(L, R.ctx, 5, 10)  # B now at [a+10, a+10+b)
    R.dec(0, 0, A, False)
    L.llama_memory_seq_cp(mem, 5, 0, -1, -1)
    say(f"  seq 0 after copying B in at [{a + 10}, {a + 10 + b}) with a gap of 10: {R.rng(0)}")
    ok_low, msg = try_dec(0, a, toks(np.random.default_rng(1), 10, R.n_vocab))
    verdict("E4b filling the gap below copied-in cells is refused (next batch must start at pos_max + 1)", not ok_low,
            msg[:160])
    ok_hi, _ = try_dec(0, a + 10 + b, C)
    verdict("E4b decoding at pos_max + 1 after a gap of positions with no cells is accepted", ok_hi)

    # masking by position, not by the order of the cells in memory
    R.clear_all()
    R.dec(0, 0, A, False)
    R.dec(0, a, B, False)
    ref = R.dec(0, a + b, C)
    R.clear_all()
    R.dec(0, 0, A, False)
    R.dec(0, a, B, False)
    kc.park(L, R.ctx, 0, a, a + b, 5)
    R.clear(0)
    R.dec(9, 0, toks(np.random.default_rng(2), a, R.n_vocab), False)  # fill the freed low cells
    R.dec(0, 0, A, False)  # so A now lands in cells after B's
    R.clear(9)
    kc.place(L, R.ctx, 5, 0)
    st = kc.parse_state(kc.save(L, R.ctx, 0))
    raw = R.raw_state(0)
    phys = _phys_positions(raw)
    out = R.dec(0, a + b, C)
    say(f"  positions of seq 0's cells in memory order: {phys[:6]} ... {phys[-6:]} (monotone: "
        f"{bool(np.all(np.diff(phys) > 0))})")
    tol = max(1e-3, 1.5 * max(FLOOR.values(), default=0.0))  # cells in another memory order: any-perturbation floor
    verdict(f"E4c B's cells before A's in memory: logits == reference within the noise floor (rel < {tol:.3g})",
            diff(out, ref)[1] < tol and int(np.argmax(out)) == int(np.argmax(ref)), fmt(out, ref))
    del st


def _phys_positions(raw):
    import struct
    off = 4
    n = struct.unpack_from("<I", raw, off)[0]
    off += 4
    pos = []
    for _ in range(n):
        p, k = struct.unpack_from("<iI", raw, off)
        off += 8 + 4 * k
        pos.append(p)
    return np.array(pos)


def layer0_kv(model_path, tokens, positions):
    """Layer-0 K (after k-norm and NEOX RoPE) and V of tokens, in numpy from the GGUF: they depend only on the token,
    so they check the parser independently of llama.cpp."""
    import gguf

    rd = gguf.GGUFReader(model_path)
    arch = bytes(rd.fields["general.architecture"].parts[-1]).decode()
    f = lambda k: rd.fields[f"{arch}.{k}"].parts[-1][0]  # noqa: E731
    eps, base = float(f("attention.layer_norm_rms_epsilon")), float(f("rope.freq_base"))
    n_kv, hd = int(f("attention.head_count_kv")), int(f("attention.key_length"))
    T = {t.name: t for t in rd.tensors}

    def W(name):
        t = T[name]
        return gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float64).reshape(-1, int(t.shape[0]))

    E = W("token_embd.weight")[tokens]
    rms = lambda x, w: x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w  # noqa: E731
    h = rms(E, W("blk.0.attn_norm.weight").ravel())
    k = (h @ W("blk.0.attn_k.weight").T).reshape(len(tokens), n_kv, hd)
    k = rms(k, W("blk.0.attn_k_norm.weight").ravel())
    v = h @ W("blk.0.attn_v.weight").T
    half = hd // 2
    inv = base ** (-np.arange(half) * 2.0 / hd)
    ang = np.asarray(positions)[:, None] * inv[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x0, x1 = k[..., :half], k[..., half:]
    k = np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], -1).reshape(len(tokens), -1)
    return k, v


def e5(R, A, B, C, ref, model_path, numpy_check):
    say("\nE5 save / restore one sequence that holds only the line's cells; parse K and V")
    L = R.L
    a, b = len(A), len(B)
    R.clear_all()
    R.dec(0, 0, A, False)
    R.dec(0, a, B, False)
    kc.park(L, R.ctx, 0, a, a + b, 4)
    R.clear(0)
    blob = kc.save(L, R.ctx, 4)
    d = kc.parse_state(blob)
    n_kv_dim = d["k"].shape[2]
    say(f"  {len(blob)} bytes for {b} cells ({len(blob) / b:.0f} per cell); v_trans={d['v_trans']}, "
        f"k_type={d['k_type']}, k {d['k'].shape}, v {d['v'].shape}, positions {d['pos'][0]}..{d['pos'][-1]}")
    hd = n_kv_dim // R.n_head_kv
    verdict("E5 parsed shapes: (n_layer, cells, n_head_kv * head_dim)",
            d["k"].shape == (R.n_layer, b, R.n_head_kv * hd) and d["v"].shape[:2] == (R.n_layer, b)
            and list(d["pos"]) == list(range(a, a + b)))
    if numpy_check:
        k0, v0 = layer0_kv(model_path, B, list(range(a, a + b)))
        dk = np.max(np.abs(d["k"][0] - k0)) / np.max(np.abs(k0))
        dv = np.max(np.abs(d["v"][0] - v0)) / np.max(np.abs(v0))
        verdict("E5 layer-0 K and V from the parser == numpy from the GGUF weights (rel < 2e-3, f16)",
                dk < 2e-3 and dv < 2e-3, f"K rel {dk:.2g}, V rel {dv:.2g}")
    L.llama_memory_clear(L.llama_get_memory(R.ctx), True)
    kc.restore(L, R.ctx, blob, 6)
    say(f"  after llama_memory_clear and restore into seq 6: {R.rng(6)}")
    R.dec(0, 0, A, False)
    end = kc.place(L, R.ctx, 6, 0)
    out = R.dec(0, end, C)
    tol = max(1e-3, 1.5 * max(FLOOR.values(), default=0.0))  # cells in another memory order: any-perturbation floor
    verdict(f"E5 restored cells, placed after A: logits == reference within the noise floor (rel < {tol:.3g})",
            diff(out, ref)[1] < tol and int(np.argmax(out)) == int(np.argmax(ref)), fmt(out, ref))
    d2 = kc.parse_state(kc.save(L, R.ctx, 6))
    verdict("E5 round trip: K, V and positions identical after save -> restore -> save",
            np.array_equal(d2["k"], d["k"]) and np.array_equal(d2["v"], d["v"]) and np.array_equal(d2["pos"], d["pos"]))
    # restoring into a sequence that holds other cells wipes it first
    R.clear_all()
    R.dec(0, 0, A, False)
    before = R.rng(0)
    kc.restore(L, R.ctx, blob, 0)
    verdict("E5 restore into seq 0 removes seq 0's own cells first (so restore into a spare sequence)",
            R.rng(0) == (a, a + b - 1), f"seq 0 {before} -> {R.rng(0)}")
    # export after a shift: the positions and the re-rotated K
    R.clear_all()
    kc.restore(L, R.ctx, blob, 6)
    kc.shift(L, R.ctx, 6, 50)
    d3 = kc.parse_state(kc.save(L, R.ctx, 6))
    same_v = np.array_equal(d3["v"], d["v"])
    say(f"  after a +50 shift: positions {d3['pos'][0]}..{d3['pos'][-1]}, V unchanged: {same_v}, K changed by max "
        f"{np.max(np.abs(d3['k'] - d['k'])):.3g}")
    verdict("E5 export after a shift: V untouched, positions moved", same_v and d3["pos"][0] == a + 50)
    return len(blob) / b, hd


def e6(R, model_path, rng, args):
    say("\nE6 many parked lines; memory and cost of more sequences in a unified cache")
    L = R.L
    sizes = {}
    for nseq in (2, 16, 64):
        n0 = len(LOG)
        ctx = R.new_ctx(args.n_ctx, nseq)
        kv = [s.strip() for s in LOG[n0:] if "KV buffer size" in s or "llama_kv_cache_unified: size" in s]
        sizes[nseq] = tuple(s.split("=")[1].split("MiB")[0].strip() for s in kv if "KV buffer size" in s)
        L.llama_free(ctx)
        say(f"  n_seq_max {nseq:2d}: {' | '.join(kv) or '(no KV line in the log)'}")
    verdict("E6 KV buffer is the same for n_seq_max 2, 16 and 64 (unified: one stream of n_ctx cells)",
            len(set(sizes.values())) == 1 and bool(sizes[2]), f"{sizes[2]} MiB")
    ctx = R.new_ctx(args.n_ctx, 16)
    X, n_lines, line_len, pre = None, 10, 60, 300
    t_line = []
    for k in range(n_lines):
        X = toks(rng, pre, R.n_vocab)
        line = toks(rng, line_len, R.n_vocab)
        kc.decode(L, ctx, 1, 0, tokens=X, logits_last=False)
        kc.decode(L, ctx, 1, pre, tokens=line, logits_last=False)
        kc.park(L, ctx, 1, pre, pre + line_len, 2 + k)
        kc.clear(L, ctx, 1)
        t0 = time.perf_counter()
        kc.shift(L, ctx, 2 + k, 40 + k * 70 - pre)
        t_line.append(time.perf_counter() - t0)
    ranges = [kc.pos_range(L, ctx, 2 + k) for k in range(n_lines)]
    say(f"  {n_lines} lines parked in seqs 2..{n_lines + 1}: {ranges[:3]} ... (one shift + update: "
        f"{np.mean(t_line) * 1000:.2f} ms)")
    verdict("E6 10 parked lines coexist", all(r[1] - r[0] + 1 == line_len for r in ranges))

    def step_time(c):
        kc.clear(L, c, 0)
        kc.decode(L, c, 0, 0, tokens=toks(rng, 100, R.n_vocab), logits_last=False)
        t0 = time.perf_counter()
        for i in range(40):
            kc.decode(L, c, 0, 100 + i, tokens=[5])
        return (time.perf_counter() - t0) / 40

    t_parked = step_time(ctx)
    L.llama_free(ctx)
    ctx2 = R.new_ctx(args.n_ctx, 16)
    t_empty = step_time(ctx2)
    L.llama_free(ctx2)
    say(f"  one-token decode in seq 0: {t_empty * 1000:.2f} ms with nothing parked, {t_parked * 1000:.2f} ms with "
        f"{n_lines * line_len} parked cells (attention spans every used cell of the unified cache, masked)")
    # sequence ids at or above n_seq_max
    ctx3 = R.new_ctx(args.n_ctx, 4)
    n0 = len(LOG)
    try:
        kc.decode(L, ctx3, 6, 0, tokens=toks(rng, 8, R.n_vocab), logits_last=False)
        accepted = True
    except RuntimeError:
        accepted = False
    blob = kc.save(L, ctx3, 6) if accepted else b""
    st = _phys_meta_nseq(blob) if blob else None
    ok_restore = None
    if blob:
        kc.clear(L, ctx3, 6)
        buf = (ctypes.c_uint8 * len(blob)).from_buffer_copy(blob)
        ok_restore = L.llama_state_seq_set_data(ctx3, buf, len(blob), 6) != 0
    say(f"  n_seq_max 4, decode into seq 6: accepted={accepted}; its saved cells carry n_seq_id={st}; "
        f"restore ok={ok_restore}; log: {' '.join(s.strip() for s in LOG[n0:] if 'error' in s.lower())[:200]}")
    verdict("E6 keep seq ids < n_seq_max (a higher id decodes, but its state cannot be saved/restored)",
            True, "informational")
    L.llama_free(ctx3)


def _phys_meta_nseq(raw):
    import struct
    if struct.unpack_from("<I", raw, 4)[0] == 0:
        return "no cells"
    return struct.unpack_from("<iI", raw, 8)[1]


def e7(R, per_cell_measured, hd):
    say("\nE7 memory arithmetic")
    this = kc.kv_bytes_per_cell(R.n_layer, R.n_head_kv, hd, hd)
    say(f"  this model: {R.n_layer} layers x {R.n_head_kv} KV heads x {hd} x (K+V) x 2 B = {this} B per cell; "
        f"state bytes per parked cell measured in E5: {per_cell_measured:.0f}")
    q = kc.kv_bytes_per_cell(64, 8, 128, 128)
    say(f"  Qwen3-32B (64 layers, 8 KV heads of 128, f16): {q} B = {q / 1024:.0f} KiB per cell")
    for n in (4096, 8192, 12288, 16384):
        say(f"    n_ctx {n:5d}: {q * n / 2**30:.2f} GiB")
    for n in (40, 80):
        say(f"    one spoken line of {n} tokens: {q * n / 2**20:.1f} MiB; 10 parked lines: {10 * q * n / 2**20:.0f} MiB")


def timing(R, args):
    """Speed on this hardware, for the cost estimate: one K-shift update (it rotates the K of every cell of the cache,
    used or not, build_graph_shift), a prompt of --prompt-tokens tokens in one call, and 40 single-token decodes."""
    say(f"\nTiming ({'GPU' if args.gpu else 'CPU'}, n_ctx {args.n_ctx})")
    L, ctx = R.L, R.ctx
    rng = np.random.default_rng(7)
    n = min(args.prompt_tokens, args.n_ctx - 100)
    prompt = toks(rng, n, R.n_vocab)
    R.clear_all()
    R.dec(0, 0, prompt[:16], False)  # warm-up
    L.llama_synchronize(ctx)
    R.clear_all()
    t0 = time.perf_counter()
    R.dec(0, 0, prompt)
    L.llama_synchronize(ctx)
    t_prompt = time.perf_counter() - t0
    t0 = time.perf_counter()
    for i in range(40):
        R.dec(0, n + i, [prompt[i]])
    L.llama_synchronize(ctx)
    t_step = (time.perf_counter() - t0) / 40
    mem = L.llama_get_memory(ctx)
    shifts = []
    for k in range(3):
        L.llama_memory_seq_add(mem, 0, -1, -1, 1 if k % 2 == 0 else -1)
        t0 = time.perf_counter()
        L.llama_kv_self_update(ctx)
        L.llama_synchronize(ctx)
        shifts.append(time.perf_counter() - t0)
    R.clear_all()
    say(f"  prompt of {n} tokens: {t_prompt:.3f} s ({n / t_prompt:.0f} tokens/s)")
    say(f"  single-token decode: {t_step * 1000:.2f} ms ({1 / t_step:.1f} tokens/s), after a {n}-token prompt")
    say(f"  one K-shift update over the whole cache ({args.n_ctx} cells): "
        f"{np.median(shifts) * 1000:.2f} ms (median of 3; the first {shifts[0] * 1000:.2f} ms)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--gpu", action="store_true", help="offload every layer (CUDA build)")
    ap.add_argument("--prompt-tokens", type=int, default=1400, help="prompt length for the timing")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--numpy-check", choices=("auto", "on", "off"), default="auto",
                    help="layer-0 K/V from the GGUF in numpy (auto: only for models narrower than 1024)")
    ap.add_argument("--show-log", action="store_true")
    ap.add_argument("--flash-attn", action="store_true", help="context with flash attention (V not transposed)")
    ap.add_argument("--only", help="comma-separated subset of e0,e1,e2,e3,e3b,e4,e5,e6,e7,timing (default: all)")
    args = ap.parse_args()
    want = set(args.only.split(",")) if args.only else None
    run = lambda name: want is None or name in want  # noqa: E731
    R = Run(args.model, args.n_ctx, 16, args.gpu, args.threads, args.flash_attn)
    say(f"model {args.model}: n_layer {R.n_layer}, n_embd {R.n_embd}, n_head {R.n_head}, n_head_kv {R.n_head_kv}, "
        f"vocab {R.n_vocab}; context n_ctx {args.n_ctx}, n_seq_max 16, kv_unified, f16 KV, "
        f"flash_attn {'on' if args.flash_attn else 'off'}, {'GPU' if args.gpu else 'CPU'}")
    rng = np.random.default_rng(args.seed)
    A, B, C, X = (toks(rng, n, R.n_vocab) for n in (12, 20, 8, 40))
    if run("e0"):
        e0(R, np.random.default_rng(args.seed + 100), A, B, C)
    ref = e1(R, A, B, C) if run("e1") or run("e5") else None
    if run("e2"):
        e2(R, A, B, C, deltas=[5, 300, 2000, -7, -300, -2000])
    if run("e3"):
        e3(R, rng, A, B, C, X)
    if run("e3b"):
        e3b(R, rng, R.n_vocab)
    if run("e4"):
        e4(R, A, B, C)
    per_cell, hd = None, None
    if run("e5"):
        numpy_check = args.numpy_check == "on" or (args.numpy_check == "auto" and R.n_embd < 1024)
        per_cell, hd = e5(R, A, B, C, ref, args.model, numpy_check)
    if run("e6"):
        e6(R, args.model, rng, args)
    if run("e7") and per_cell:
        e7(R, per_cell, hd)
    if run("timing"):
        timing(R, args)
    if args.show_log:
        print("".join(LOG))
    bad = [n for n, ok in RESULTS if not ok]
    say(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} checks passed" + (": FAILED " + "; ".join(bad) if bad else ""))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
