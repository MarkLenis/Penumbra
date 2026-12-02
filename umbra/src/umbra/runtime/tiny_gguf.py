"""Minimal synthetic random-weights GGUF builders for CPU/CI testing (Qwen3 & Llama 3).

Generates small, valid GGUF v3 files (default 4L x 64) that ``llama.cpp`` loads
directly on CPU (``n_gpu_layers=0``) while exercising every architectural mechanism
(RMSNorm, GQA, RoPE, SwiGLU, and Qwen3 per-head q/k RMSNorm vs Llama 3 without q/k norm).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _byte_tokens() -> list[str]:
    """GPT-2 byte-to-unicode table: 256 single-byte tokens for a byte-level BPE vocab."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    table = dict(zip(bs, cs))
    return [chr(table[b]) for b in range(256)]


def _build_bpe_vocab(
    specials: list[str], n_merges: int = 128
) -> tuple[list[str], list[int], list[str]]:
    import gguf

    toks = _byte_tokens()
    letters = "etaoinshrdlucmfwypvbgk"
    merges: list[str] = []
    seen = set(toks)
    for a in letters:
        for b in letters:
            if len(merges) >= n_merges:
                break
            pair = a + b
            if pair not in seen:
                merges.append(f"{a} {b}")
                toks.append(pair)
                seen.add(pair)
    toks.extend(specials)
    types = [int(gguf.TokenType.NORMAL)] * (len(toks) - len(specials)) + [
        int(gguf.TokenType.CONTROL)
    ] * len(specials)
    return toks, types, merges


def make_tiny_qwen3(
    out_path: str | Path,
    *,
    n_layer: int = 4,
    n_embd: int = 64,
    n_head: int = 4,
    n_head_kv: int = 2,
    head_dim: int | None = None,
    n_ff: int = 128,
    n_merges: int = 128,
    seed: int = 0,
    n_ctx_train: int = 2048,
    rope_base: float = 1_000_000.0,
    scale: float = 0.08,
    tied_embeddings: bool = False,
) -> Path:
    """Build a tiny random-weights ``qwen3`` GGUF file (with per-head q/k RMSNorm)."""
    import gguf

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    hd = n_embd // n_head if head_dim is None else int(head_dim)

    rng = np.random.default_rng(seed)
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    toks, types, merges = _build_bpe_vocab(specials, n_merges=n_merges)
    n_vocab = len(toks)

    w = gguf.GGUFWriter(str(out), "qwen3")
    w.add_name("tiny-qwen3-random")
    w.add_context_length(n_ctx_train)
    w.add_embedding_length(n_embd)
    w.add_block_count(n_layer)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head_kv)
    w.add_key_length(hd)
    w.add_value_length(hd)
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

    def add_t(name: str, *shape: int, s: float = scale, base: float = 0.0) -> None:
        w.add_tensor(name, (base + s * rng.standard_normal(shape)).astype(np.float32))

    add_t("token_embd.weight", n_vocab, n_embd, s=1.0)
    add_t("output_norm.weight", n_embd, s=0.1, base=1.0)
    if not tied_embeddings:
        add_t("output.weight", n_vocab, n_embd, s=0.3)

    for i in range(n_layer):
        add_t(f"blk.{i}.attn_norm.weight", n_embd, s=0.1, base=1.0)
        add_t(f"blk.{i}.attn_q.weight", n_head * hd, n_embd, s=0.25)
        add_t(f"blk.{i}.attn_k.weight", n_head_kv * hd, n_embd, s=0.25)
        add_t(f"blk.{i}.attn_v.weight", n_head_kv * hd, n_embd)
        add_t(f"blk.{i}.attn_output.weight", n_embd, n_head * hd)
        add_t(f"blk.{i}.attn_q_norm.weight", hd, s=0.1, base=1.0)
        add_t(f"blk.{i}.attn_k_norm.weight", hd, s=0.1, base=1.0)
        add_t(f"blk.{i}.ffn_norm.weight", n_embd, s=0.1, base=1.0)
        add_t(f"blk.{i}.ffn_gate.weight", n_ff, n_embd)
        add_t(f"blk.{i}.ffn_up.weight", n_ff, n_embd)
        add_t(f"blk.{i}.ffn_down.weight", n_embd, n_ff)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return out


def make_tiny_llama3(
    out_path: str | Path,
    *,
    n_layer: int = 4,
    n_embd: int = 64,
    n_head: int = 4,
    n_head_kv: int = 2,
    head_dim: int | None = None,
    n_ff: int = 128,
    n_merges: int = 128,
    seed: int = 1,
    n_ctx_train: int = 2048,
    rope_base: float = 500_000.0,
    scale: float = 0.08,
    tied_embeddings: bool = False,
) -> Path:
    """Build a tiny random-weights ``llama`` (Llama 3 style: RoPE, GQA, SwiGLU, no q/k norm) GGUF."""
    import gguf

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    hd = n_embd // n_head if head_dim is None else int(head_dim)
    if n_head * hd != n_embd:
        raise ValueError(f"llama architecture requires n_head * head_dim == n_embd ({n_head}*{hd} != {n_embd})")

    rng = np.random.default_rng(seed)
    specials = ["<|begin_of_text|>", "<|end_of_text|>", "<|eot_id|>"]
    toks, types, merges = _build_bpe_vocab(specials, n_merges=n_merges)
    n_vocab = len(toks)

    w = gguf.GGUFWriter(str(out), "llama")
    w.add_name("tiny-llama3-random")
    w.add_context_length(n_ctx_train)
    w.add_embedding_length(n_embd)
    w.add_block_count(n_layer)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head_kv)
    w.add_key_length(hd)
    w.add_value_length(hd)
    w.add_rope_dimension_count(hd)
    w.add_rope_freq_base(rope_base)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("llama-bpe")
    w.add_token_list(toks)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_bos_token_id(n_vocab - 3)
    w.add_eos_token_id(n_vocab - 2)
    w.add_add_bos_token(True)

    def add_t(name: str, *shape: int, s: float = scale, base: float = 0.0) -> None:
        w.add_tensor(name, (base + s * rng.standard_normal(shape)).astype(np.float32))

    add_t("token_embd.weight", n_vocab, n_embd, s=1.0)
    add_t("output_norm.weight", n_embd, s=0.1, base=1.0)
    if not tied_embeddings:
        add_t("output.weight", n_vocab, n_embd, s=0.3)

    for i in range(n_layer):
        add_t(f"blk.{i}.attn_norm.weight", n_embd, s=0.1, base=1.0)
        add_t(f"blk.{i}.attn_q.weight", n_head * hd, n_embd, s=0.25)
        add_t(f"blk.{i}.attn_k.weight", n_head_kv * hd, n_embd, s=0.25)
        add_t(f"blk.{i}.attn_v.weight", n_head_kv * hd, n_embd)
        add_t(f"blk.{i}.attn_output.weight", n_embd, n_head * hd)
        add_t(f"blk.{i}.ffn_norm.weight", n_embd, s=0.1, base=1.0)
        add_t(f"blk.{i}.ffn_gate.weight", n_ff, n_embd)
        add_t(f"blk.{i}.ffn_up.weight", n_ff, n_embd)
        add_t(f"blk.{i}.ffn_down.weight", n_embd, n_ff)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return out
