"""Where do the 20 GB of Qwen3.6-35B-A3B Q4_K_M go? Bytes and parameters per tensor group, from the GGUF header.

    llm-mafia-game\\.venv\\Scripts\\python smoke\\smoke2\\moe_offload\\gguf_breakdown.py [model.gguf]
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import gguf

HERE = Path(__file__).resolve().parent
path = sys.argv[1] if len(sys.argv) > 1 else r"D:\llm\models\Qwen3.6-35B-A3B-Q4_K_M.gguf"
r = gguf.GGUFReader(path)


def group(name):
    if re.search(r"ffn_(up|gate|down|gate_up)_exps", name):
        return "routed experts (ffn_*_exps)"
    if re.search(r"ffn_(up|gate|down)_shexp", name) or "shexp" in name:
        return "shared expert"
    if "ffn_gate_inp" in name:
        return "router"
    if name.startswith("token_embd"):
        return "token embedding (lookup, stays on CPU)"
    if name.startswith("output.") or name == "output.weight":
        return "output layer (lm_head)"
    if re.search(r"attn_(q|k|v|output|qkv|gate)|ssm_|attn_norm|post_attention_norm|_norm", name):
        return "attention / linear attention / norms"
    return "other"


agg = defaultdict(lambda: {"bytes": 0, "params": 0, "types": set()})
for t in r.tensors:
    g = agg[group(t.name)]
    g["bytes"] += int(t.n_bytes)
    g["params"] += int(t.n_elements)
    g["types"].add(t.tensor_type.name)
total_b = sum(v["bytes"] for v in agg.values())
total_p = sum(v["params"] for v in agg.values())
rows = []
for k, v in sorted(agg.items(), key=lambda kv: -kv[1]["bytes"]):
    rows.append({"group": k, "GB": round(v["bytes"] / 1e9, 2), "share": round(v["bytes"] / total_b, 3),
                 "params_B": round(v["params"] / 1e9, 3), "bits_per_param": round(8 * v["bytes"] / v["params"], 2),
                 "types": sorted(v["types"])})
    print(f"{k:45} {v['bytes'] / 1e9:6.2f} GB {v['bytes'] / total_b:6.1%}  {v['params'] / 1e9:7.3f} B params "
          f"{8 * v['bytes'] / v['params']:5.2f} bit/param  {sorted(v['types'])}")
print(f"{'total':45} {total_b / 1e9:6.2f} GB          {total_p / 1e9:7.3f} B params")
n_layers = r.fields[[k for k in r.fields if k.endswith(".block_count")][0]].parts[-1][0]
exp = agg["routed experts (ffn_*_exps)"]
print(f"routed experts per layer: {exp['bytes'] / n_layers / 1e9:.3f} GB ({n_layers} layers)")
(HERE / "logs").mkdir(exist_ok=True)
(HERE / "logs" / "gguf_breakdown.json").write_text(json.dumps(
    {"file": path, "total_GB": round(total_b / 1e9, 2), "total_params_B": round(total_p / 1e9, 3),
     "layers": int(n_layers), "routed_experts_GB_per_layer": round(exp["bytes"] / n_layers / 1e9, 3),
     "groups": rows}, indent=1), encoding="utf-8")
