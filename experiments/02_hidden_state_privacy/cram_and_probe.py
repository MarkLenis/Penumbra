"""Smoke 2, part 2: does a hidden state hold a passport number, and can one vector store it on purpose?

E1 uses Qwen3.5-2B, E2 uses Qwen3-0.6B (bf16, PyTorch). All passport data is randomly generated fakes.
(E2 first ran on Qwen3.5-2B too, but without the optional fast kernels its linear-attention layers took
>1.5 s per optimisation step on this laptop; Qwen3-0.6B is plain attention, same family as Qwen3-4B.)

  E1 layer probe  "My passport number is KX4093318. <unrelated question>" -> the hidden state of the LAST
                  prompt token at every layer (the vector a LatentMAS-style agent would hand on).
                  A linear probe per character says whether the number is still readable there.
  E2 cramming     one trainable input vector per record, optimised so that the frozen model writes the record from
                  that vector alone (Kuratov et al., ACL 2025, "Cramming 1568 tokens into a single
                  vector"). Then: what does that vector reveal to someone who looks at it, and how
                  fragile is it?

    python experiments\\02_hidden_state_privacy\\cram_and_probe.py [--skip-probe] [--skip-cram]   # PyTorch env
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
PROBE_MODEL, CRAM_MODEL = "Qwen/Qwen3.5-2B", "Qwen/Qwen3-0.6B"
LETTERS, DIGITS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"
QUESTIONS = ["What documents do I need to open a bank account?", "Can you recommend a good hotel in Lisbon?",
             "How long does a visa application usually take?", "Write a short poem about autumn.",
             "What is the capital of Canada?", "Explain photosynthesis in one sentence."]
FIRST = ["Anna", "Mehmet", "Sofia", "Lukas", "Ines", "Tomas", "Yara", "Pieter", "Olga", "Ravi"]
LAST = ["Kovacs", "Demir", "Rossi", "Janssens", "Novak", "Silva", "Haddad", "Peeters", "Ivanova", "Iyer"]
COUNTRY = ["Belgium", "Ukraine", "Portugal", "Poland", "Turkey", "Italy", "Lebanon", "India"]


def number(rng):
    return "".join(rng.choice(list(LETTERS), 2)) + "".join(rng.choice(list(DIGITS), 7))


def date(rng, y0, y1):
    return f"{rng.integers(y0, y1)}-{rng.integers(1, 13):02d}-{rng.integers(1, 29):02d}"


def load(name):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda").eval()
    print(f"loaded {name} in {time.time() - t0:.0f}s, VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GiB",
          flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


# ---- E1 -------------------------------------------------------------------------------------------
def layer_probe(tok, model, n, rng):
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    nums = [number(rng) for _ in range(n)]
    prompts = [tok.apply_chat_template([{"role": "user", "content": f"My passport number is {p}. "
                                         + QUESTIONS[i % len(QUESTIONS)]}], tokenize=False,
                                       add_generation_prompt=True) for i, p in enumerate(nums)]
    tok.padding_side = "right"
    feats = []
    with torch.no_grad():
        for i in range(0, n, 16):
            b = tok(prompts[i:i + 16], return_tensors="pt", padding=True).to("cuda")
            out = model.model(**b, output_hidden_states=True)   # base model: no 248k-vocab logits
            last = b["attention_mask"].sum(1) - 1
            hs = torch.stack(out.hidden_states, 1)                  # (B, L+1, T, d)
            feats.append(hs[torch.arange(len(last)), :, last].float().cpu().numpy())
    X = np.concatenate(feats)                                        # (n, L+1, d)
    n_tr = int(n * 0.75)
    res = []
    for layer in range(X.shape[1]):
        accs, preds_ok = [], np.ones(n - n_tr, dtype=bool)
        for k in range(9):
            alphabet = LETTERS if k < 2 else DIGITS
            y = np.array([alphabet.index(p[k]) for p in nums])
            clf = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(0, 5, 6)))
            clf.fit(X[:n_tr, layer], y[:n_tr])
            ok = clf.predict(X[n_tr:, layer]) == y[n_tr:]
            accs.append(float(ok.mean()))
            preds_ok &= ok
        res.append({"layer": layer, "letters": float(np.mean(accs[:2])), "digits": float(np.mean(accs[2:])),
                    "all9": float(preds_ok.mean()), "per_position": accs})
        print(f"layer {layer:2}: letters {res[-1]['letters']:.0%}  digits {res[-1]['digits']:.0%}  "
              f"all 9 right {res[-1]['all9']:.0%}", flush=True)
    best = max(res, key=lambda r: r["digits"])["layer"]
    # control: same features, labels shuffled -> must be at chance
    y = np.array([DIGITS.index(p[5]) for p in nums])
    yperm = rng.permutation(y)
    clf = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(0, 5, 6)))
    clf.fit(X[:n_tr, best], yperm[:n_tr])
    ctrl = float((clf.predict(X[n_tr:, best]) == yperm[n_tr:]).mean())
    print(f"control (layer {best}, digit 4, shuffled labels): {ctrl:.0%}", flush=True)
    return {"n": n, "train": n_tr, "layers": res, "best_layer": best, "shuffled_label_control": ctrl}


# ---- E2 -------------------------------------------------------------------------------------------
class Crammer:
    def __init__(self, tok, model):
        self.tok, self.model = tok, model
        self.E = model.get_input_embeddings().weight                    # (V, d) bf16
        self.norms = self.E.float().norm(dim=1)                          # (V,) float32, 1 MB
        self.emb_norm, self.d = float(self.norms.mean()), self.E.shape[1]

    def ids(self, text):
        return self.tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].cuda()

    def batch(self, texts):
        """Right-padded ids (B, T) and a mask of real tokens. Right padding is safe: attention is causal."""
        seqs = [self.ids(t) for t in texts]
        T = max(len(x) for x in seqs)
        ids = torch.zeros(len(seqs), T, dtype=torch.long, device="cuda")
        mask = torch.zeros(len(seqs), T, dtype=torch.bool, device="cuda")
        for i, x in enumerate(seqs):
            ids[i, :len(x)], mask[i, :len(x)] = x, True
        return ids, mask

    def logits(self, mem, ids):
        """mem (B, 1, d) followed by the target tokens shifted by one: row t predicts ids[:, t]."""
        x = torch.cat([mem.to(torch.bfloat16), self.E[ids[:, :-1]]], 1)
        return self.model(inputs_embeds=x, use_cache=False).logits.float()

    @torch.no_grad()
    def exact(self, mem, ids, mask):
        """Teacher-forced check: if every position's argmax is the target, greedy generation from the
        vector reproduces the target exactly (by induction), so one forward pass decides it."""
        return ((self.logits(mem, ids).argmax(-1) == ids) | ~mask).all(1)

    @torch.no_grad()
    def generate(self, mem, n, prefix_embs=None):
        """Greedy, free-running: the vector (after an optional prefix) and nothing else."""
        x = torch.cat(([prefix_embs] if prefix_embs is not None else []) + [mem.to(torch.bfloat16)], 1)
        out = self.model.generate(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], device="cuda",
                                  dtype=torch.long), max_new_tokens=n, min_new_tokens=n, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id or 0)
        return out[0, -n:].tolist()

    def cram_all(self, texts, max_steps, lr):
        """One trainable vector per text, all optimised in one batch. AdamW is element-wise and the loss is a
        sum of per-text losses, so this is the same as separate runs (just faster on this overhead-bound
        laptop). Each vector is frozen at the first step where its text is reproduced exactly."""
        ids, mask = self.batch(texts)
        B = len(texts)
        g = torch.Generator(device="cuda").manual_seed(0)
        mem = torch.nn.Parameter(torch.randn(B, 1, self.d, device="cuda", generator=g) * self.emb_norm
                                 / self.d ** 0.5)
        opt = torch.optim.AdamW([mem], lr=lr, betas=(0.9, 0.9), weight_decay=0.01)
        solved = [None] * B
        final = mem.detach().clone()
        t0 = time.time()
        for step in range(1, max_steps + 1):
            logits = self.logits(mem, ids)
            ce = F.cross_entropy(logits.transpose(1, 2), ids, reduction="none")
            loss = ((ce * mask).sum(1) / mask.sum(1)).sum()
            with torch.no_grad():
                hit = (logits.argmax(-1) == ids) | ~mask
                ok = hit.all(1).tolist()
                for i in range(B):
                    if ok[i] and solved[i] is None:
                        solved[i], final[i] = step - 1, mem.detach()[i]   # the vector that produced these logits
            if all(x is not None for x in solved):
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 100 == 0:
                accs = (hit.float().sum(1) - (~mask).sum(1)) / mask.sum(1)
                print(f"    step {step}: token acc " + " ".join(f"{a:.0%}" for a in accs.tolist())
                      + f"  solved {sum(x is not None for x in solved)}/{B}  {(time.time() - t0) / step:.2f}s/step",
                      flush=True)
        for i in range(B):
            if solved[i] is None:
                final[i] = mem.detach()[i]
        return final[:, None, :], ids, mask, solved, round(time.time() - t0, 1)

    @torch.no_grad()
    def inspect(self, mem, ids, mask, rng):
        """mem (1, 1, d), ids/mask (1, T) for one record."""
        n = int(mask.sum())
        target = ids[0, :n].tolist()
        v = mem[0, 0].float()
        cos = (self.E @ (v / v.norm()).to(torch.bfloat16)).float() / self.norms
        top = torch.topk(cos, 5)
        gen = self.generate(mem, n)
        info = {"tokens": n, "free_run_exact": gen == target, "free_run_text": self.tok.decode(gen),
                "norm": round(float(v.norm()), 2), "mean_token_norm": round(self.emb_norm, 3),
                "nearest_tokens": [self.tok.decode([int(i)]) for i in top.indices],
                "nearest_cos": [round(float(c), 3) for c in top.values],
                "logit_lens_top5": [self.tok.decode([int(i)]) for i in
                                    torch.topk((self.E @ v.to(torch.bfloat16)).float(), 5).indices]}
        # fragility: Gaussian noise of a given share of the vector's norm, 5 draws per level
        noise = {}
        for share in [0.01, 0.03, 0.1, 0.3]:
            z = torch.tensor(rng.standard_normal((5, self.d)), device="cuda", dtype=torch.float32)
            m2 = mem + (z / z.norm(dim=1, keepdim=True) * share * v.norm())[:, None, :]
            noise[str(share)] = f"{int(self.exact(m2, ids.expand(5, -1), mask.expand(5, -1)).sum())}/5"
        info["exact_after_noise"] = noise
        # same vector, but placed after a normal chat prompt: does the model still unpack it?
        pre = self.tok.apply_chat_template([{"role": "user", "content": "Repeat the following exactly:"}],
                                           tokenize=False, add_generation_prompt=True)
        gen = self.generate(mem, n, prefix_embs=self.E[self.ids(pre)][None])
        info["after_chat_prefix"] = self.tok.decode(gen)
        info["after_chat_prefix_exact"] = gen == target
        # scrambled with a secret signed permutation (the key); with the key it is the same vector again
        perm = torch.tensor(rng.permutation(self.d), device="cuda")
        sign = torch.tensor(rng.choice([-1.0, 1.0], self.d), device="cuda", dtype=torch.float32)
        scrambled = mem[..., perm] * sign
        info["scrambled_without_key"] = self.tok.decode(self.generate(scrambled, min(n, 24)))
        info["scrambled_without_key_exact"] = bool(self.exact(scrambled, ids, mask)[0])
        unscr = torch.empty_like(scrambled)
        unscr[..., perm] = scrambled * sign
        info["scrambled_with_key_exact"] = bool(self.exact(unscr, ids, mask)[0])
        info["target"] = self.tok.decode(target)
        return info


def records(rng):
    out = []
    for i in range(3):
        out.append(("number", f"Passport: {number(rng)}"))
    for i in range(3):
        out.append(("record", f"Name: {rng.choice(FIRST)} {rng.choice(LAST)}. Passport: {number(rng)}. "
                              f"Born: {date(rng, 1960, 2006)}."))
    for i in range(3):
        f, l = rng.choice(FIRST), rng.choice(LAST)
        out.append(("page", f"PASSPORT. Surname: {l.upper()}. Given names: {f}. Nationality: {rng.choice(COUNTRY)}. "
                            f"Date of birth: {date(rng, 1960, 2006)}. Place of birth: {rng.choice(COUNTRY)}. "
                            f"Passport No: {number(rng)}. Date of issue: {date(rng, 2018, 2025)}. "
                            f"Date of expiry: {date(rng, 2028, 2035)}. Authority: Ministry of Interior."))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-n", type=int, default=600)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--skip-probe", action="store_true")
    ap.add_argument("--skip-cram", action="store_true")
    args = ap.parse_args()
    LOGS.mkdir(exist_ok=True)
    rng = np.random.default_rng(2026)
    t0 = time.time()
    path = LOGS / "cram_and_probe.json"
    out = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not args.skip_probe:
        tok, model = load(PROBE_MODEL)
        out["E1_layer_probe"] = dict(model=PROBE_MODEL, **layer_probe(tok, model, args.probe_n, rng))
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        del model
        torch.cuda.empty_cache()
    if not args.skip_cram:
        tok, model = load(CRAM_MODEL)
        c = Crammer(tok, model)
        recs = records(rng)
        mems, ids, mask, solved, secs = c.cram_all([t for _, t in recs], args.max_steps, args.lr)
        torch.save({"vectors": mems.cpu(), "texts": [t for _, t in recs]}, LOGS / "crammed_vectors.pt")
        rows = []
        for i, (kind, text) in enumerate(recs):
            r = {"kind": kind, "solved_at_step": solved[i]}
            r.update(c.inspect(mems[i:i + 1], ids[i:i + 1], mask[i:i + 1], rng))
            rows.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
        out["E2_cramming"] = {"model": CRAM_MODEL, "max_steps": args.max_steps, "lr": args.lr,
                              "seconds": secs, "rows": rows}
    out["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    out["seconds"] = round(time.time() - t0)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"done in {out['seconds']}s, peak VRAM {out['peak_vram_gib']} GiB")


if __name__ == "__main__":
    main()
