# CPU-only prechecks: tokenizer padding side, rendered latent_mas prompts, DynamicCache API in this transformers.
import sys, argparse, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party" / "LatentMAS"))
from transformers import AutoTokenizer, DynamicCache
from prompts import build_agent_message_sequential_latent_mas
from models import _past_length, _cache_summary

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", use_fast=True)
print("padding_side:", tok.padding_side, "| pad:", tok.pad_token, tok.pad_token_id, "| eos:", tok.eos_token, tok.eos_token_id,
      "| len(tok):", len(tok))
print("<think> special?", tok.convert_tokens_to_ids("<think>"), "in all_special_ids:", tok.convert_tokens_to_ids("<think>") in tok.all_special_ids)

args = argparse.Namespace(model_name="Qwen/Qwen3-4B", task="gsm8k")
q = "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four."
for role in ["planner", "critic", "refiner", "judger"]:
    msgs = build_agent_message_sequential_latent_mas(role=role, question=q, method="latent_mas", args=args)
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    sys_ids = tok(tok.apply_chat_template(msgs[:1], tokenize=False), add_special_tokens=False)["input_ids"]
    print(f"{role:8s} prompt_tokens={len(ids)}  system_block_tokens={len(sys_ids)}")
    if role == "planner":
        print("---- rendered planner prompt (repr, first/last 200 chars) ----")
        print(repr(text[:200])); print("..."); print(repr(text[-120:]))

# batch padding demo
enc = tok([text, text[:len(text)//2]], return_tensors="pt", padding=True, add_special_tokens=False)
print("batch mask row1 first/last 3:", enc["attention_mask"][1][:3].tolist(), enc["attention_mask"][1][-3:].tolist())

# DynamicCache API
c = DynamicCache()
for l in range(2):
    c.update(torch.zeros(1, 8, 5, 128, dtype=torch.bfloat16), torch.zeros(1, 8, 5, 128, dtype=torch.bfloat16), l)
print("DynamicCache attrs: layers" if hasattr(c, "layers") else "", "key_cache" if hasattr(c, "key_cache") else "")
print("_past_length:", _past_length(c), "| summary:", _cache_summary(c))
