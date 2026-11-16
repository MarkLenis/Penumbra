"""A tiny random-weights GGUF with Qwen3's architecture, for the KV-transplant checks (feasibility.py) on a machine
that cannot download a real model.

Architecture "qwen3" as llama.cpp loads it (vendor/llama.cpp/src/llama-model.cpp, case LLM_ARCH_QWEN3): RMSNorm,
GQA, per-head q/k RMSNorm, NEOX RoPE, SwiGLU, and an untied output.weight (like Qwen3-32B, which does not tie its
embeddings). The tokenizer is a byte-level "gpt2" BPE with the 256 byte tokens and a few merges: enough for
llama.cpp to load the vocabulary; the checks feed token ids, not text.

The weights are random, so the logits mean nothing; the checks only compare logits computed two ways. The default
sizes are small (4 layers, n_embd 128, 4 heads, 2 KV heads of 32) but keep every mechanism the 32B uses.

    python experiments/17_kv_line/make_tiny_gguf.py --out data/logs/kv_line/tiny-qwen3.gguf
The .gguf is not committed (data/logs/ is git-ignored).
"""
import argparse
from pathlib import Path

import numpy as np


def byte_tokens():
    """GPT-2's byte-to-unicode table: the 256 single-byte tokens of a byte-level BPE."""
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


def build(out, n_layer=4, n_embd=128, n_head=4, n_head_kv=2, head_dim=32, n_ff=256, n_merges=128, seed=0,
          n_ctx_train=32768, rope_base=1_000_000.0, scale=0.08):
    import gguf

    rng = np.random.default_rng(seed)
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
    toks += specials
    n_vocab = len(toks)
    types = [gguf.TokenType.NORMAL] * (n_vocab - len(specials)) + [gguf.TokenType.CONTROL] * len(specials)

    w = gguf.GGUFWriter(str(out), "qwen3")
    w.add_name("tiny-qwen3-random")
    w.add_context_length(n_ctx_train)
    w.add_embedding_length(n_embd)
    w.add_block_count(n_layer)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head_kv)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_rope_freq_base(rope_base)
    w.add_layer_norm_rms_eps(1e-6)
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

    # numpy shape = (rows, cols) = llama.cpp's {ne0 = cols, ne1 = rows}
    t("token_embd.weight", n_vocab, n_embd, s=1.0)
    t("output_norm.weight", n_embd, s=0.1, base=1.0)
    t("output.weight", n_vocab, n_embd, s=0.3)
    for i in range(n_layer):
        t(f"blk.{i}.attn_norm.weight", n_embd, s=0.1, base=1.0)
        t(f"blk.{i}.attn_q.weight", n_head * head_dim, n_embd, s=0.25)
        t(f"blk.{i}.attn_k.weight", n_head_kv * head_dim, n_embd, s=0.25)
        t(f"blk.{i}.attn_v.weight", n_head_kv * head_dim, n_embd)
        t(f"blk.{i}.attn_output.weight", n_embd, n_head * head_dim)
        t(f"blk.{i}.attn_q_norm.weight", head_dim, s=0.1, base=1.0)
        t(f"blk.{i}.attn_k_norm.weight", head_dim, s=0.1, base=1.0)
        t(f"blk.{i}.ffn_norm.weight", n_embd, s=0.1, base=1.0)
        t(f"blk.{i}.ffn_gate.weight", n_ff, n_embd)
        t(f"blk.{i}.ffn_up.weight", n_ff, n_embd)
        t(f"blk.{i}.ffn_down.weight", n_embd, n_ff)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return n_vocab


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="data/logs/kv_line/tiny-qwen3.gguf")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--embd", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_vocab = build(out, n_layer=a.layers, n_embd=a.embd, seed=a.seed)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, vocab {n_vocab})")


if __name__ == "__main__":
    main()
