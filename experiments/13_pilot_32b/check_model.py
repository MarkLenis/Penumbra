"""Checks a GGUF before it plays the latent channels (#83): the sizes LatentEngine reads from the model, whether the
input and output embeddings are tied, and whether the weights, the two KV caches and the embedding table fit the
GPU and the RAM. Nothing is loaded on the GPU: the numbers come from the GGUF header, plus a dequantized sample of
embedding rows.

    python experiments/13_pilot_32b/check_model.py models/Qwen3-32B-Q4_K_M.gguf --vram-gib 39.4 --ram-gib 83

Why each number matters:
- n_embd, n_layer, n_kv_heads, head sizes: tensors.model_dims() reads the same from the loaded model, for the bytes
  of a message; LatentEngine takes n_embd from the model, so nothing in the engine is sized for the 4B.
- tied: Qwen3-4B has no output.weight (the output layer reuses token_embd), so a last hidden state lives in the input
  space and LatentMAS's realignment matrix is about the identity: latent_translation "identity" is LatentMAS's method
  there. Without tying it is not, since our "identity" only rescales h. "soft" and "hard" use the output logits and
  the input table only, so they work either way.
- VRAM: an upper estimate for llama-cpp-python as the batch runner uses it: all layers on the GPU, the game context
  (n_ctx) and the latent context (latent.LATENT_CTX), f16 KV, n_ubatch 512, no flash attention.
- RAM: the input-embedding table in float32 (LatentEngine.embedding_table, for soft and hard), twice while it is
  being dequantized.

Exit code 0: fits (or no --vram-gib / --ram-gib given); 1: an estimate exceeds the GPU or the RAM; 2: not a usable GGUF.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from penumbra.channels import tensors  # noqa: E402
from penumbra.channels.latent import LATENT_CTX, N_BATCH  # noqa: E402

GIB = 2**30
CUDA_OVERHEAD = 0.5 * GIB  # CUDA context and cuBLAS workspace


def meta(reader, key, default=None):
    """A scalar or string value of the GGUF header."""
    import gguf

    f = reader.fields.get(key)
    if f is None:
        return default
    value = f.parts[f.data[0]]
    if f.types and f.types[0] == gguf.GGUFValueType.STRING:
        return bytes(value).decode("utf-8")
    return value[0].item()


def rows(tensor, idx):
    """Rows idx of a 2-D (possibly quantized) tensor, dequantized to float32."""
    import gguf

    return gguf.quants.dequantize(tensor.data[idx], tensor.tensor_type).astype(np.float32).reshape(len(idx), -1)


def inspect(path, n_ctx=4096, sample_rows=2048, seed=0):
    import gguf

    reader = gguf.GGUFReader(str(path))
    arch = meta(reader, "general.architecture", "")
    by_name = {t.name: t for t in reader.tensors}
    if "token_embd.weight" not in by_name:
        raise ValueError("no token_embd.weight in the GGUF")
    te = by_name["token_embd.weight"]
    n_embd = int(meta(reader, f"{arch}.embedding_length") or te.shape[0])
    n_vocab = int(te.shape[1])
    n_head = int(meta(reader, f"{arch}.attention.head_count"))
    head_k = int(meta(reader, f"{arch}.attention.key_length") or n_embd // n_head)
    dims = {"n_embd": n_embd, "n_layer": int(meta(reader, f"{arch}.block_count")),
            "n_kv_heads": int(meta(reader, f"{arch}.attention.head_count_kv") or n_head),
            "head_dim_k": head_k, "head_dim_v": int(meta(reader, f"{arch}.attention.value_length") or head_k)}

    out = by_name.get("output.weight")
    cosine = None
    if out is not None:  # untied: how far apart are the input and the output row of the same token?
        idx = np.sort(np.random.default_rng(seed).choice(n_vocab, size=min(sample_rows, n_vocab), replace=False))
        a, b = rows(te, idx), rows(out, idx)
        cosine = float(np.mean(np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)))

    kv_token = tensors.kv_bytes_per_token(dims)
    compute = sum((n_vocab + ctx * n_head) * N_BATCH * 4 for ctx in (n_ctx, LATENT_CTX))  # logits + KQ, f32
    vram = {"weights": os.path.getsize(path), "kv_game": n_ctx * kv_token, "kv_latent": LATENT_CTX * kv_token,
            "compute": compute, "cuda": CUDA_OVERHEAD}
    table = n_vocab * n_embd * 4
    return {"file": Path(path).name, "arch": arch, "dims": dims, "n_head": n_head, "n_vocab": n_vocab,
            "token_embd_type": te.tensor_type.name, "tied": out is None, "in_out_cosine": cosine,
            "kv_bytes_per_token": kv_token, "message_bytes_L16": 16 * n_embd * tensors.FP16,
            "vram_bytes": vram, "vram_total_gib": round(sum(vram.values()) / GIB, 1),
            "ram_table_gib": round(table / GIB, 2), "ram_peak_gib": round(2 * table / GIB, 2),
            "n_ctx": n_ctx, "latent_ctx": LATENT_CTX}


def report(r, vram_gib=None, ram_gib=None):
    """(lines, ok) for a result of inspect()."""
    d = r["dims"]
    lines = [f"{r['file']} ({r['arch']}): n_embd {d['n_embd']}, {d['n_layer']} layers, {r['n_head']} heads, "
             f"{d['n_kv_heads']} KV heads of {d['head_dim_k']}/{d['head_dim_v']}, vocab {r['n_vocab']}, "
             f"token_embd {r['token_embd_type']}",
             f"one L-16 message: {r['message_bytes_L16']:,} bytes; KV cache: {r['kv_bytes_per_token'] / 1024:.0f} KiB "
             "per token"]
    if r["tied"]:
        lines.append("embeddings: tied (no output.weight). latent_translation identity is LatentMAS's method as it is.")
    else:
        lines.append(f"embeddings: NOT tied (output.weight present; input and output row of the same token: mean "
                     f"cosine {r['in_out_cosine']:.2f}). identity only rescales h, so without LatentMAS's realignment "
                     "matrix it is not LatentMAS's method on this model; soft and hard work as they are.")
    v = r["vram_bytes"]
    lines.append(f"VRAM, upper estimate: {r['vram_total_gib']} GiB = weights {v['weights'] / GIB:.1f} + KV "
                 f"{v['kv_game'] / GIB:.1f} (game, {r['n_ctx']}) + {v['kv_latent'] / GIB:.1f} (latent, "
                 f"{r['latent_ctx']}) + compute {v['compute'] / GIB:.1f} + CUDA {v['cuda'] / GIB:.1f}")
    lines.append(f"RAM for the embedding table: {r['ram_table_gib']} GiB, {r['ram_peak_gib']} GiB while dequantizing")
    ok = True
    if vram_gib is not None:
        fits = r["vram_total_gib"] <= vram_gib
        ok &= fits
        lines.append(f"GPU {vram_gib} GiB: {'fits' if fits else 'DOES NOT FIT (the model load or a long game fails)'}")
    if ram_gib is not None:
        fits = r["ram_peak_gib"] + 2 <= ram_gib  # 2 GiB for Python, llama.cpp's host buffers and the notebook
        ok &= fits
        lines.append(f"RAM {ram_gib} GiB: {'fits' if fits else 'DOES NOT FIT'}")
    return lines, ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="the GGUF file")
    ap.add_argument("--n-ctx", type=int, default=4096, help="the batch config's n_ctx (default 4096)")
    ap.add_argument("--vram-gib", type=float, help="the GPU's memory, to check the estimate against")
    ap.add_argument("--ram-gib", type=float, help="the machine's RAM, to check the embedding table against")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    args = ap.parse_args(argv)
    try:
        r = inspect(args.model, n_ctx=args.n_ctx)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"cannot read {args.model}: {e}", file=sys.stderr)
        return 2
    lines, ok = report(r, args.vram_gib, args.ram_gib)
    print(json.dumps(r, indent=1) if args.json else "\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
