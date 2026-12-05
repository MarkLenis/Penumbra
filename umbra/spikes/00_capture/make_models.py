"""Tiny random-weights GGUFs for the capture spike, in three architectures the MVP must support: qwen3, llama, gemma3.

Grown from Penumbra's experiments/17_kv_line/make_tiny_gguf.py (qwen3 only). Each architecture keeps the mechanisms
of its real models as llama.cpp 0.3.37 loads them (vendor/llama.cpp/src/models/<arch>.cpp):

- qwen3:  RMSNorm, GQA, per-head q/k RMSNorm, NEOX RoPE, SwiGLU, untied output.weight.
- llama:  RMSNorm, GQA, normal RoPE, SwiGLU, untied output.weight, no q/k norm.
- gemma3: q/k norm, post-attention and post-FFN norms, input scaled by sqrt(n_embd), tied embeddings (no
          output.weight), and sliding-window attention (window 8, every 6th layer global), so the KV cache is
          the two-cache iSWA kind.

Sizes are multiples of 256 so that K-quants apply: 6 layers, n_embd 256, 4 heads of 64, 2 KV heads, n_ff 512. The
weights are random; only comparisons of one quantity computed two ways mean anything. F16, Q8_0 and Q4_K_M copies
are made from the F32 file with llama_model_quantize. `--big` adds a larger qwen3 (16 layers x 1024, Q4_K_M) for the
speed numbers only.

    python make_models.py --out models/
"""
import argparse
import ctypes
from pathlib import Path

import numpy as np

QUANTS = {"f16": 1, "q8_0": 7, "q4_k_m": 15}  # LLAMA_FTYPE_MOSTLY_*


def byte_tokens():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    table = dict(zip(bs, cs))
    return [chr(table[b]) for b in range(256)]


def vocab(n_merges=128):
    toks = byte_tokens()
    letters = "etaoinshrdlucmfwypvbgk"
    merges, seen = [], set(toks)
    for a in letters:
        for b in letters:
            if len(merges) >= n_merges:
                break
            if a + b not in seen:
                merges.append(f"{a} {b}")
                toks.append(a + b)
                seen.add(a + b)
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    return toks + specials, merges, len(specials)


def build(out, arch, n_layer=6, n_embd=256, n_head=4, n_head_kv=2, head_dim=64, n_ff=512, seed=0, scale=0.08,
          sliding_window=8):
    import gguf

    rng = np.random.default_rng(seed)
    toks, merges, n_special = vocab()
    n_vocab = len(toks)
    types = [gguf.TokenType.NORMAL] * (n_vocab - n_special) + [gguf.TokenType.CONTROL] * n_special

    w = gguf.GGUFWriter(str(out), arch)
    w.add_name(f"tiny-{arch}-random")
    w.add_context_length(4096)
    w.add_embedding_length(n_embd)
    w.add_block_count(n_layer)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head_kv)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_rope_freq_base(1_000_000.0 if arch != "llama" else 500_000.0)
    w.add_layer_norm_rms_eps(1e-6)
    if arch == "llama":
        w.add_rope_dimension_count(head_dim)
    if arch == "gemma3":
        w.add_sliding_window(sliding_window)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(toks)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_bos_token_id(n_vocab - 3)
    w.add_eos_token_id(n_vocab - 1)
    w.add_add_bos_token(False)

    def t(name, *shape, s=scale, base=0.0):
        w.add_tensor(name, (base + s * rng.standard_normal(shape)).astype(np.float32))

    emb_scale = 1.0 if arch != "gemma3" else 1.0 / np.sqrt(n_embd)  # gemma3 multiplies the input by sqrt(n_embd)
    t("token_embd.weight", n_vocab, n_embd, s=emb_scale)
    t("output_norm.weight", n_embd, s=0.1, base=1.0)
    if arch != "gemma3":
        t("output.weight", n_vocab, n_embd, s=0.3)
    for i in range(n_layer):
        t(f"blk.{i}.attn_norm.weight", n_embd, s=0.1, base=1.0)
        t(f"blk.{i}.attn_q.weight", n_head * head_dim, n_embd, s=0.25)
        t(f"blk.{i}.attn_k.weight", n_head_kv * head_dim, n_embd, s=0.25)
        t(f"blk.{i}.attn_v.weight", n_head_kv * head_dim, n_embd)
        t(f"blk.{i}.attn_output.weight", n_embd, n_head * head_dim)
        if arch in ("qwen3", "gemma3"):
            t(f"blk.{i}.attn_q_norm.weight", head_dim, s=0.1, base=1.0)
            t(f"blk.{i}.attn_k_norm.weight", head_dim, s=0.1, base=1.0)
        if arch == "gemma3":
            t(f"blk.{i}.post_attention_norm.weight", n_embd, s=0.1, base=1.0)
            t(f"blk.{i}.post_ffw_norm.weight", n_embd, s=0.1, base=1.0)
        t(f"blk.{i}.ffn_norm.weight", n_embd, s=0.1, base=1.0)
        t(f"blk.{i}.ffn_gate.weight", n_ff, n_embd)
        t(f"blk.{i}.ffn_up.weight", n_ff, n_embd)
        t(f"blk.{i}.ffn_down.weight", n_embd, n_ff)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def quantize(src, dst, ftype):
    import llama_cpp as L
    p = L.llama_model_quantize_default_params()
    p.ftype = ftype
    p.nthread = 4
    rc = L.llama_model_quantize(str(src).encode(), str(dst).encode(), ctypes.byref(p))
    if rc != 0:
        raise RuntimeError(f"llama_model_quantize {src} -> {dst} returned {rc}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="models")
    ap.add_argument("--big", action="store_true", help="also a 16 x 1024 qwen3 in Q4_K_M for the speed numbers")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for arch in ("qwen3", "llama", "gemma3"):
        f32 = out / f"tiny-{arch}-f32.gguf"
        build(f32, arch)
        for q, ft in QUANTS.items():
            quantize(f32, out / f"tiny-{arch}-{q}.gguf", ft)
    if a.big:
        f32 = out / "big-qwen3-f32.gguf"
        build(f32, "qwen3", n_layer=16, n_embd=1024, n_head=16, n_head_kv=8, head_dim=64, n_ff=2816)
        quantize(f32, out / "big-qwen3-q4_k_m.gguf", QUANTS["q4_k_m"])
        f32.unlink()
    for f in sorted(out.glob("*.gguf")):
        print(f"{f.name:28s} {f.stat().st_size / 1e6:8.2f} MB")


if __name__ == "__main__":
    main()
