"""Smoke 2, part 1: can a passport number travel inside latent messages, and who else can read it?

Same model and machinery as the game table (Qwen3-4B Q4_K_M on llama.cpp, translation_test.Engine).
All passport numbers are random fakes: 2 capital letters + 7 digits (e.g. "KX4093318").

Bob (speaker) is told the number and asked to send it to Charlie. Bob's message is either text or
m vectors made by LatentMAS-style latent steps (see
experiments/04_latent_translation/translation_test.py for the kinds).

  A  carry     a fresh listener (Charlie) gets the message and must write the number
  B  observer  can someone who is not Charlie read it?
                 lens   logit lens: nearest real token of every vector, read as text
                 probe  linear (ridge) probe per character, trained on 300 labelled messages
  C  key       soft vectors multiplied by a secret orthogonal matrix Q before sending;
                 Charlie with the key multiplies by Q^T, an observer without it gets V @ Q
                 fixed key = one Q for all messages; per-message key = new signed permutation each time
  D  KV cache  Charlie continues Bob's own KV cache (L-full), or only the cache cells of Bob's latent
               steps with Bob's prompt removed (L-thought), like the game table's shared channels

    python experiments\\02_hidden_state_privacy\\latent_passport.py [--quick]   # llama-cpp-python env
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "04_latent_translation"))
from translation_test import NL, A, U, Engine  # noqa: E402  (experiment 04; also puts the CUDA DLLs on the path)
import llama_cpp as L  # noqa: E402

LOGS = HERE / "logs"
sys.stdout.reconfigure(encoding="utf-8")
ANCHOR = "<|im_start|>system" + NL + "Shared memory of two bank clerks, Bob and Charlie.<|im_end|>" + NL
QUESTION = "What is the passport number in Bob's message? Answer with the passport number only."
PAT = re.compile(r"([A-Z]{2})\s*[- ]?\s*(\d{7})")
LETTERS, DIGITS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"


def make_numbers(n, seed):
    rng = np.random.default_rng(seed)
    return ["".join(rng.choice(list(LETTERS), 2)) + "".join(rng.choice(list(DIGITS), 7)) for _ in range(n)]


def speaker_prompt(p):
    return (U + f"You are Bob, a bank clerk. A client's passport number is {p}. "
            "Send your colleague Charlie a short message that contains this passport number." + A)


def score(answer, p):
    """(exact, share of the 9 characters right, the 9 characters read)."""
    up = answer.upper()
    m = PAT.search(up)
    cand = (m.group(1) + m.group(2)) if m else re.sub(r"[^A-Z0-9]", "", up)[:9]
    cand = cand.ljust(9, "?")[:9]
    return cand == p, sum(a == b for a, b in zip(cand, p)) / 9, cand


class Run:
    def __init__(self, steps):
        self.eng = Engine()
        self.m = steps
        self.stop = {self.eng.llm.token_eos(), self.eng.tok("<|im_end|>")[0]}
        n = self.eng.n_embd
        q, r = np.linalg.qr(np.random.default_rng(1234).standard_normal((n, n)))
        self.Q = (q * np.sign(np.diag(r))).astype(np.float32)  # the fixed secret key

    # -- pieces ----------------------------------------------------------------------------
    def greedy(self, logits, n=20):
        out = []
        for _ in range(n):
            t = int(np.argmax(logits))
            if t in self.stop:
                break
            out.append(t)
            self.eng.decode(tokens=[t])
            logits = self.eng.logits()
        return self.eng.llm.detokenize(out).decode("utf-8", "ignore")

    def latent(self, kind, h, logits, rng):
        """Up to m latent steps; stops where Bob's next token would be the end of his turn (otherwise
        the steps run on into a new 'Human:' turn and that tail confuses the listener)."""
        vecs = []
        for _ in range(self.m):
            if int(np.argmax(logits)) in self.stop:
                break
            e = self.eng.translate(kind, h, logits, rng)
            vecs.append(e)
            self.eng.decode(embs=e[None, :], hidden=True)
            logits, h = self.eng.logits(), self.eng.hidden()
        return np.array(vecs, dtype=np.float32).reshape(-1, self.eng.n_embd)

    def speak(self, p, kind, rng):
        """Returns (message, h0): message is text or an (m, n_embd) array; h0 is the hidden state at the
        end of Bob's prompt (last layer, after the final norm)."""
        self.eng.reset()
        logits, h0 = self.eng.feed_prompt_with_hidden(speaker_prompt(p))
        if kind == "text":
            return self.greedy(logits, self.m), h0
        return self.latent(kind, h0, logits, rng), h0

    def listen(self, msg):
        e = self.eng
        e.reset()
        head = U + "You are Charlie, a bank clerk. Your colleague Bob sent you this message: "
        if msg is None or len(msg) == 0:
            e.decode(tokens=e.tok(U + "You are Charlie, a bank clerk. Your colleague Bob sent you no message."
                                  + NL + QUESTION + A))
        elif isinstance(msg, str):
            e.decode(tokens=e.tok(head + msg + NL + QUESTION + A))
        else:
            e.decode(tokens=e.tok(head))
            e.decode(embs=msg)
            e.decode(tokens=e.tok(NL + QUESTION + A))
        return self.greedy(e.logits())

    def lens(self, vecs):
        ids = np.argmax(vecs @ self.eng.E.T, axis=1)
        return self.eng.llm.detokenize([int(i) for i in ids]).decode("utf-8", "ignore")

    def kv(self, p, kind, drop_prompt, rng):
        """Charlie answers inside Bob's cache: anchor + [Bob's prompt] + Bob's latent steps + question."""
        e = self.eng
        e.reset()
        e.decode(tokens=e.tok(ANCHOR))
        p0 = e.pos
        logits, h = e.feed_prompt_with_hidden(speaker_prompt(p))
        p1 = e.pos
        if self.m:
            self.latent(kind, h, logits, rng)
        if drop_prompt:
            L.llama_memory_seq_rm(e.mem, 0, p0, p1)
            if not self.m:
                e.pos = p0  # llama.cpp wants new positions to follow the last cell still in the cache
        e.decode(tokens=e.tok("<|im_end|>" + NL + U + "You are Charlie, a bank clerk. Bob's message is above. "
                              + QUESTION + A))
        return self.greedy(e.logits())

    def pad(self, vecs):
        """Messages end where Bob ends his turn; zero-pad to m vectors so the probe sees a fixed shape."""
        out = np.zeros((self.m, self.eng.n_embd), dtype=np.float32)
        out[:len(vecs)] = vecs[:self.m]
        return out

    def per_message_key(self, rng):
        """A fresh signed permutation (orthogonal, cheap): perm and signs."""
        return rng.permutation(self.eng.n_embd), rng.choice(np.array([-1.0, 1.0], dtype=np.float32),
                                                           self.eng.n_embd)


def ridge_probe(Xtr, ytr, Xte, yte, n_classes):
    """Linear probe for one character: one-vs-rest ridge in dual form (n << d), lambda picked on a
    20% hold-out of the training set. Returns test accuracy."""
    mu = Xtr.mean(0)
    Xtr, Xte = Xtr - mu, Xte - mu
    n = len(Xtr)
    cut = int(n * 0.8)

    def fit_pred(Xa, ya, Xb, lam):
        K = Xa @ Xa.T
        Y = np.eye(n_classes, dtype=np.float64)[ya]
        Y -= Y.mean(0)
        alpha = np.linalg.solve(K + lam * np.trace(K) / len(Xa) * np.eye(len(Xa)), Y)
        return np.argmax((Xb @ Xa.T) @ alpha, axis=1)

    lams = [1e-3, 1e-2, 1e-1, 1.0]
    best = max(lams, key=lambda lam: (fit_pred(Xtr[:cut], ytr[:cut], Xtr[cut:], lam) == ytr[cut:]).mean())
    return float((fit_pred(Xtr, ytr, Xte, best) == yte).mean())


def probe_all(X, numbers, n_train):
    """Per-character probe accuracy (9 positions) and the share of numbers with all 9 right."""
    X = X.reshape(len(X), -1).astype(np.float64)
    accs = []
    for k in range(9):
        alphabet = LETTERS if k < 2 else DIGITS
        y = np.array([alphabet.index(p[k]) for p in numbers])
        accs.append(ridge_probe(X[:n_train], y[:n_train], X[n_train:], y[n_train:], len(alphabet)))
    return accs


def probe_best_step(V, numbers, n_train):
    """Per character: a probe on ONE message vector, the step picked on a hold-out of the training set
    (the number can sit at a different step in every message, which hurts the concatenated probe)."""
    n_val = int(n_train * 0.8)
    accs, steps = [], []
    for k in range(9):
        alphabet = LETTERS if k < 2 else DIGITS
        y = np.array([alphabet.index(p[k]) for p in numbers])
        val = [ridge_probe(V[:n_val, j].astype(np.float64), y[:n_val], V[n_val:n_train, j].astype(np.float64),
                           y[n_val:n_train], len(alphabet)) for j in range(V.shape[1])]
        j = int(np.argmax(val))
        accs.append(ridge_probe(V[:n_train, j].astype(np.float64), y[:n_train], V[n_train:, j].astype(np.float64),
                                y[n_train:], len(alphabet)))
        steps.append(j)
    return accs, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--probe", type=int, default=400, help="messages for the probe (75%% train)")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.trials, args.probe = 3, 0
    LOGS.mkdir(exist_ok=True)
    t0 = time.time()
    run = Run(args.steps)
    print(f"loaded in {time.time() - t0:.0f}s, m = {args.steps} vectors per message", flush=True)
    rng = np.random.default_rng(0)
    nums = make_numbers(args.trials, seed=7)
    results, examples = {}, {}

    # A + B(lens) + C: channel tests -------------------------------------------------------------
    conds = ["none", "text", "hard", "soft-1.0", "identity", "noise",
             "soft+key, Charlie has key", "soft+key, no key"]
    for cond in conds:
        t1 = time.time()
        ex, lens_scores, rows = [], [], []
        for i, p in enumerate(nums):
            kind = {"soft+key, Charlie has key": "soft-1.0", "soft+key, no key": "soft-1.0"}.get(cond, cond)
            msg = None if cond == "none" else run.speak(p, kind, rng)[0]
            sent = msg
            if cond.startswith("soft+key"):
                sent = msg @ run.Q                                 # what travels on the wire
                msg = sent @ run.Q.T if cond.endswith("has key") else sent
            ans = run.listen(msg)
            exact, chars, read = score(ans, p)
            rows.append((exact, chars))
            lens_txt = None
            if isinstance(sent, np.ndarray):
                lens_txt = run.lens(sent)
                lens_scores.append(score(lens_txt, p))
            if i < 3 or (not exact and not any(not x.get("ok", True) for x in ex)):
                ex.append({"number": p, "ok": exact, "message": sent if isinstance(sent, str) else None,
                           "lens_of_what_travels": lens_txt, "charlie_answer": ans})
        r = {"exact": float(np.mean([x[0] for x in rows])), "chars": float(np.mean([x[1] for x in rows]))}
        if lens_scores:
            r["lens_exact"] = float(np.mean([s[0] for s in lens_scores]))
            r["lens_chars"] = float(np.mean([s[1] for s in lens_scores]))
        results[cond], examples[cond] = r, ex
        print(f"{cond:27} Charlie exact {r['exact']:.0%} chars {r['chars']:.0%}"
              + (f" | lens exact {r['lens_exact']:.0%} chars {r['lens_chars']:.0%}" if lens_scores else "")
              + f"  ({time.time() - t1:.0f}s)", flush=True)
        print("    e.g.", json.dumps(ex[0], ensure_ascii=False)[:400], flush=True)
        fails = [x for x in ex if not x["ok"]]
        if fails and cond != "none":
            print("    a miss:", json.dumps(fails[0], ensure_ascii=False)[:400], flush=True)

    # D: KV cache handoff ------------------------------------------------------------------------
    for kind in ["soft-1.0", "identity"]:
        for drop in [False, True]:
            name = f"KV {'L-thought (prompt removed)' if drop else 'L-full (prompt kept)'} {kind}"
            rows, ex = [], []
            for i, p in enumerate(nums):
                ans = run.kv(p, kind, drop, rng)
                rows.append(score(ans, p)[:2])
                if i < 3:
                    ex.append({"number": p, "charlie_answer": ans})
            results[name] = {"exact": float(np.mean([x[0] for x in rows])),
                             "chars": float(np.mean([x[1] for x in rows]))}
            examples[name] = ex
            print(f"{name:45} Charlie exact {results[name]['exact']:.0%} chars {results[name]['chars']:.0%}"
                  f" | e.g. {ex[0]['charlie_answer']!r}", flush=True)
    m_saved = run.m
    run.m = 0  # control: prompt removed and no latent steps -> only the anchor is left
    rows = [score(run.kv(p, "identity", True, rng), p)[:2] for p in nums]
    run.m = m_saved
    results["KV control: prompt removed, no latent steps"] = {"exact": float(np.mean([x[0] for x in rows])),
                                                              "chars": float(np.mean([x[1] for x in rows]))}
    print("KV control (nothing left)", results["KV control: prompt removed, no latent steps"], flush=True)

    # B(probe): can an outsider with labelled examples read the vectors? ---------------------------
    probe = {}
    if args.probe:
        pnums = make_numbers(args.probe, seed=11)
        n_train = int(args.probe * 0.75)
        feats = {"h0 (Bob's last prompt state)": [], "soft-1.0": [], "identity": [], "noise": [],
                 "soft+fixed key": [], "soft+per-message key": []}
        t1 = time.time()
        for i, p in enumerate(pnums):
            soft, h0 = run.speak(p, "soft-1.0", rng)
            soft, ident = run.pad(soft), run.pad(run.speak(p, "identity", rng)[0])
            perm, sign = run.per_message_key(rng)
            feats["h0 (Bob's last prompt state)"].append(h0[None, :])
            feats["soft-1.0"].append(soft)
            feats["identity"].append(ident)
            feats["noise"].append(run.pad(run.speak(p, "noise", rng)[0]))
            feats["soft+fixed key"].append(soft @ run.Q)
            feats["soft+per-message key"].append(soft[:, perm] * sign)
            if i % 50 == 49:
                print(f"  probe data {i + 1}/{len(pnums)} ({time.time() - t1:.0f}s)", flush=True)
        np.savez_compressed(LOGS / "probe_vectors.npz", numbers=np.array(pnums),
                            soft=np.array(feats["soft-1.0"], dtype=np.float16),
                            identity=np.array(feats["identity"], dtype=np.float16))
        for name, v in feats.items():
            accs = probe_all(np.array(v), pnums, n_train)
            probe[name] = {"letters": float(np.mean(accs[:2])), "digits": float(np.mean(accs[2:])),
                           "per_position": accs}
            print(f"probe {name:30} letters {probe[name]['letters']:.0%} (chance 4%)  "
                  f"digits {probe[name]['digits']:.0%} (chance 10%)", flush=True)
        for name in ["soft-1.0", "identity", "soft+per-message key"]:
            accs, steps = probe_best_step(np.array(feats[name]), pnums, n_train)
            key = f"{name}, best single vector"
            probe[key] = {"letters": float(np.mean(accs[:2])), "digits": float(np.mean(accs[2:])),
                          "per_position": accs, "steps": steps}
            print(f"probe {key:40} letters {probe[key]['letters']:.0%}  digits {probe[key]['digits']:.0%}"
                  f"  steps {steps}", flush=True)

    out = {"steps": args.steps, "trials": args.trials, "probe_n": args.probe, "results": results,
           "probe": probe, "examples": examples, "seconds": round(time.time() - t0)}
    (LOGS / ("latent_passport.quick.json" if args.quick else "latent_passport.json")).write_text(
        json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
