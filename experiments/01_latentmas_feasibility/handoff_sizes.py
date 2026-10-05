# Tokenizer-only (no model run): exact KV-handoff shapes/sizes for LatentMAS sequential on the first 20 GSM8K test
# questions, following methods/latent_mas.py run_batch + models.py generate_latent_batch.
import sys, argparse, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party" / "LatentMAS"))
from transformers import AutoTokenizer, AutoConfig
from prompts import build_agent_message_sequential_latent_mas
from data import load_gsm8k

cfg = AutoConfig.from_pretrained("Qwen/Qwen3-4B")
L, H_kv, D = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim
BYTES_PER_TOKEN = L * 2 * H_kv * D * 2  # K+V, bf16
print(f"layers={L} kv_heads={H_kv} head_dim={D} -> {BYTES_PER_TOKEN} B/token = {BYTES_PER_TOKEN/2**20:.4f} MiB/token")

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", use_fast=True)
args = argparse.Namespace(model_name="Qwen/Qwen3-4B", task="gsm8k")
qs = [it["question"] for _, it in zip(range(20), load_gsm8k("test"))]
roles = ["planner", "critic", "refiner", "judger"]

def n_tokens(role, q):
    msgs = build_agent_message_sequential_latent_mas(role=role, question=q, method="latent_mas", args=args)
    return len(tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"])

counts = {r: [n_tokens(r, q) for q in qs] for r in roles}
sys_tokens = len(tok(tok.apply_chat_template([{"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."}], tokenize=False), add_special_tokens=False)["input_ids"])
q_tokens = [len(tok(q, add_special_tokens=False)["input_ids"]) for q in qs]
print(f"system block tokens={sys_tokens}; question tokens mean={st.mean(q_tokens):.1f} min={min(q_tokens)} max={max(q_tokens)}")
for r in roles:
    c = counts[r]
    print(f"{r:8s} prompt tokens: mean={st.mean(c):.1f} min={min(c)} max={max(c)}")

for m in (0, 10):
    print(f"\n=== latent_steps={m}, batch=1 (per question, mean over 20 / question 0) ===")
    past = [0] * 20
    for r in roles[:-1]:
        past = [p + counts[r][i] + m for i, p in enumerate(past)]
        mean_T = st.mean(past)
        print(f"after {r:8s}: T mean={mean_T:.1f} (q0: {past[0]})  per-layer K,V shape=[1, {H_kv}, T, {D}] x {L} layers x 2"
              f"  size mean={mean_T*BYTES_PER_TOKEN/2**20:.1f} MiB (q0: {past[0]*BYTES_PER_TOKEN/2**20:.1f} MiB)")
    if m == 0:
        print("judger receives: None (latent_mas.py:158, latent_steps == 0)")
    else:
        print(f"judger receives the whole accumulated cache above; its own prompt adds mean {st.mean(counts['judger']):.1f} tokens")

# batch=20 with right padding: each agent's segment is padded to the batch max, and pads stay in the cache
print("\n=== batch=20 (default --generate_bs), right padding ===")
for m in (0, 10):
    T = sum(max(counts[r]) + m for r in roles[:-1])
    real = st.mean([sum(counts[r][i] + m for r in roles[:-1]) for i in range(20)])
    print(f"latent_steps={m}: cache to judger K,V=[20, {H_kv}, {T}, {D}] x {L} x 2 = {20*T*BYTES_PER_TOKEN/2**20:.0f} MiB; "
          f"{T - real:.1f} of {T} positions per row are pad tokens on average (all attended: past mask is all-ones)")

# One-time transient in the first latent step: realign matrix built from fp32 copies of in/out embeddings
V = len(tok)
print(f"\nrealign-matrix transient (first latent step, even without --latent_space_realign): "
      f"2 x {V} x {cfg.hidden_size} x 4 B = {2*V*cfg.hidden_size*4/2**30:.2f} GiB")
