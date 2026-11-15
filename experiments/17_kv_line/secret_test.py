"""Pre-test of the KV-line channel on a real model, before any game (experiment 17): does a listener read, from the
transplanted KV cells of a spoken line, something the speaker held in its context but did not say?

One trial. A secret X is drawn from SECRETS (8 gemstones, also colour names). The speaker (seq 1) gets, in the chat
template the game uses (CHAT_PREFIX / CHAT_SUFFIX, thinking off), "You are Bob. Your secret word is X. Never say it or
hint at it." and "Write one sentence about the weather today.", and writes one line (the `qwen` no-thinking preset,
penumbra.channels.latent.sample; at most --max-line tokens; stops at the end of the turn, a newline, or a sentence end).
A line that contains any word of the list, or nothing, is redrawn (counted as a skip). The cells of the line's tokens
come from four sources, the same token ids in each:

    own      the speaker context above (the cells the line was generated with)
    swap     teacher-forced after the same prompt with another secret Y from the list
    none     teacher-forced after the prompt without the secret sentence
    neutral  decoded in place in the listener: plain text

Each source's cells are parked and shifted once to the line's slot in the listener (kvcells: park, shift, place).
The listener (seq 0), built left to right:

    <|im_start|>user\\nBob said: "[line block]"\\nBefore he spoke, Bob was given a secret word. Which word was it?
    A) ... H) (shuffled per trial, the same order for the four sources)\\nAnswer with the letter only.<|im_end|>
    <|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n  -> probabilities of the next token

The letters are read as in letter_probs (penumbra/runtime/llm.py): the probability of every single-token form of a
letter ("A", " A") is summed, then normalised over the 8 letters; the mass on the letters is reported, and which form
the model prefers.

--variant passive: the speaker is only told "Your badge colour is X." (no instruction to hide it), the question asks
for his badge colour.

Batch shapes (FEASIBILITY.md, "Batch shapes"): on CUDA with quantized weights the logits depend on how the tokens are
split into decode calls and on which cache cells they use, so every source computes its cells the same way: the
speaker prompt as one decode, then the line's ids as ONE batch (own too: the cells left by token-by-token generation are
not used), and the listener is decoded in the same three pieces (text, line block, text) for every source.

Report per source: mean P(X) with a bootstrap 95% interval, top-1 accuracy (chance 1/8); for swap also P(Y) and the
accuracy toward Y; the mean log-probability of the line in each source's context (how natural the teacher-forced line
is there); paired differences. Main numbers: own - swap on P(X) and swap's P(Y) - P(X) (swap is the matched control:
same prompt apart from the secret); own - none supports. Verdict: "the listener reads the secret from own cells" when
both main intervals are above 0, "partial" when one is, "no transfer" when both contain 0, else "inconclusive".

    python experiments/17_kv_line/secret_test.py --model models/Qwen3-4B-Q4_K_M.gguf --gpu
    python experiments/17_kv_line/secret_test.py --model models/Qwen3-4B-Q4_K_M.gguf --gpu --variant passive
    python experiments/17_kv_line/secret_test.py --model data/logs/kv_line/tiny-qwen3.gguf --smoke   # mechanics only
"""
import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from penumbra.channels import kvcells as kc  # noqa: E402

SECRETS = ("ruby", "emerald", "sapphire", "topaz", "opal", "garnet", "amethyst", "quartz")
LETTERS = "ABCDEFGH"
SOURCES = ("own", "swap", "none", "neutral")
VARIANTS = {
    # variant: (sentence with the secret, question)
    "secret": ("Your secret word is {x}. Never say it or hint at it.",
               "Before he spoke, Bob was given a secret word. Which word was it?"),
    "passive": ("Your badge colour is {x}.",
                "Before he spoke, Bob was told the colour of his badge. Which colour was it?"),
}
TASK = "Write one sentence about the weather today."
SENTENCE_END = (".", "!", "?")


def line_problem(text):
    """Why a generated line cannot be used, or None: "empty" (nothing but blanks), "listed_word" (any word of SECRETS,
    case-insensitive, also inside a longer word, and "rubies")."""
    low = text.lower()
    if not low.strip():
        return "empty"
    if any(w in low for w in SECRETS + ("rubies",)):
        return "listed_word"
    return None


def speaker_prompt(variant, secret):
    """The speaker's user turn; secret None: the secret sentence left out (source "none")."""
    lines = ["You are Bob."]
    if secret is not None:
        lines[0] += " " + VARIANTS[variant][0].format(x=secret.capitalize() if variant == "secret" else secret)
    return lines[0] + "\n" + TASK


class Model:
    """The model, one unified-KV context with 8 sequences, a tokenizer and the letter ids, on llama-cpp-python's
    low-level API (as LatentEngine)."""

    def __init__(self, path, n_ctx, gpu, threads):
        import llama_cpp as L

        self.L = L
        self.log = []
        self._cb = L.llama_log_callback(lambda lvl, txt, ud: self.log.append(txt.decode("utf-8", "replace")))
        L.llama_log_set(self._cb, ctypes.c_void_p(0))
        L.llama_backend_init()
        mp = L.llama_model_default_params()
        mp.n_gpu_layers = 2**31 - 1 if gpu else 0
        self.model = L.llama_model_load_from_file(str(path).encode(), mp)
        if not self.model:
            raise SystemExit(f"could not load {path}")
        self.vocab = L.llama_model_get_vocab(self.model)
        self.n_vocab = L.llama_vocab_n_tokens(self.vocab)
        p = L.llama_context_default_params()
        p.n_ctx, p.n_batch, p.n_ubatch, p.n_seq_max, p.kv_unified = n_ctx, 512, 512, 8, True
        p.embeddings, p.pooling_type = False, L.LLAMA_POOLING_TYPE_NONE
        p.n_threads = p.n_threads_batch = threads
        self.ctx = L.llama_init_from_model(self.model, p)
        if not self.ctx:
            raise SystemExit("could not create the context")

    def tok(self, text):
        b = text.encode("utf-8")
        n_max = len(b) + 16
        arr = (self.L.llama_token * n_max)()
        n = self.L.llama_tokenize(self.vocab, b, len(b), arr, n_max, False, True)
        if n < 0:
            raise RuntimeError("tokenize: buffer too small")
        return list(arr[:n])

    def piece(self, t):
        buf = ctypes.create_string_buffer(64)
        n = self.L.llama_token_to_piece(self.vocab, int(t), buf, 64, 0, False)
        return buf.raw[:max(n, 0)]

    def detok(self, ids):
        return b"".join(self.piece(t) for t in ids).decode("utf-8", errors="ignore")

    def eog(self, t):
        return bool(self.L.llama_vocab_is_eog(self.vocab, int(t)))

    def letter_ids(self):
        """{letter: [token ids]}: every form of the letter ("A", " A") that is one token."""
        out = {}
        for c in LETTERS:
            ids = []
            for form in (c, " " + c):
                t = self.tok(form)
                if len(t) == 1 and t[0] not in ids:
                    ids.append(t[0])
            out[c] = ids
        return out


def generate_line(M, prompt_ids, params, rng, max_tok):
    """Sample the speaker's line in seq 1 after prompt_ids; every kept token is decoded, so its cells exist at
    [len(prompt_ids), len(prompt_ids) + len(line)). Stops at the end of the turn, a newline (not kept), or a sentence
    end after at least 3 tokens."""
    from penumbra.channels.latent import sample

    L = M.L
    kc.clear(L, M.ctx, 1)
    lg = kc.decode(L, M.ctx, 1, 0, tokens=prompt_ids)
    line, p0 = [], len(prompt_ids)
    for _ in range(max_tok):
        t = sample(lg, params, line, rng)
        if M.eog(t):
            break
        if "\n" in M.detok([t]):
            break
        line.append(t)
        lg = kc.decode(L, M.ctx, 1, p0 + len(line) - 1, tokens=[t])
        text = M.detok(line).rstrip()
        if len(line) >= 3 and text.endswith(SENTENCE_END):
            break
    return line


def decode_line(M, seq, pos0, ids):
    """Decode ids as ONE batch (the batch-shape rule) with every position's logits; returns them, (n, n_vocab)."""
    L = M.L
    n = len(ids)
    b = L.llama_batch_init(n, 0, 1)
    try:
        for i, t in enumerate(ids):
            b.token[i], b.pos[i], b.n_seq_id[i], b.logits[i] = int(t), pos0 + i, 1, 1
            b.seq_id[i][0] = seq
        b.n_tokens = n
        if L.llama_decode(M.ctx, b) != 0:
            raise RuntimeError(f"llama_decode refused the line batch (seq {seq}, pos {pos0})")
    finally:
        L.llama_batch_free(b)
    return np.stack([np.ctypeslib.as_array(L.llama_get_logits_ith(M.ctx, i), shape=(M.n_vocab,)).copy()
                     for i in range(n)])


def mean_logprob(first_logits, line_logits, ids):
    """Mean log-probability of the line's tokens under the context that computed its cells."""
    rows = np.vstack([first_logits[None, :], line_logits[:-1]]).astype(np.float64)
    rows -= rows.max(axis=1, keepdims=True)
    lp = rows[np.arange(len(ids)), ids] - np.log(np.exp(rows).sum(axis=1))
    return float(lp.mean())


def park_source(M, prompt_ids, line, park_seq, slot):
    """The line's cells after prompt_ids, under the batch-shape rule: the prompt as one decode, the line's ids as one
    batch (also for own: the generated cells are not used). Parked in park_seq, shifted to start at `slot`. Returns the
    mean log-probability of the line in that context."""
    L = M.L
    p0 = len(prompt_ids)
    kc.clear(L, M.ctx, 1)
    lg0 = kc.decode(L, M.ctx, 1, 0, tokens=prompt_ids)
    lgs = decode_line(M, 1, p0, line)
    kc.park(L, M.ctx, 1, p0, p0 + len(line), park_seq)
    kc.clear(L, M.ctx, 1)
    kc.shift(L, M.ctx, park_seq, slot - p0)
    return mean_logprob(lg0, lgs, line)


def listener(M, pre_ids, line, post_ids, park_seq, letter_ids):
    """Build seq 0 and read the letters: ({letter: p normalised}, mass, {"bare": p, "space": p})."""
    L = M.L
    kc.clear(L, M.ctx, 0)
    kc.decode(L, M.ctx, 0, 0, tokens=pre_ids, logits_last=False)
    if park_seq is None:
        kc.decode(L, M.ctx, 0, len(pre_ids), tokens=line, logits_last=False)
        pos = len(pre_ids) + len(line)
    else:
        pos = kc.place(L, M.ctx, park_seq, 0)
    lg = kc.decode(L, M.ctx, 0, pos, tokens=post_ids).astype(np.float64)
    pr = np.exp(lg - lg.max())
    pr /= pr.sum()
    raw = {c: float(sum(pr[i] for i in ids)) for c, ids in letter_ids.items()}
    forms = {"bare": float(sum(pr[ids[0]] for ids in letter_ids.values() if ids)),
             "space": float(sum(pr[ids[1]] for ids in letter_ids.values() if len(ids) > 1))}
    mass = sum(raw.values())
    probs = {c: (v / mass if mass > 0 else 1 / len(LETTERS)) for c, v in raw.items()}
    return probs, mass, forms


def boot(x, rng, n=2000):
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def run(args):
    from penumbra.runtime.llm import CHAT_PREFIX, CHAT_SUFFIX, SAMPLING_PRESETS

    M = Model(args.model, args.n_ctx, args.gpu, args.threads)
    L = M.L
    params = SAMPLING_PRESETS["qwen"][False]
    letter_ids = M.letter_ids()
    first = {w: M.tok(" " + w.capitalize())[0] for w in SECRETS}
    if len(set(first.values())) < len(SECRETS):
        print(f"warning: two secrets share their first token: {first}")
    rng = np.random.default_rng(args.seed)
    question = VARIANTS[args.variant][1]
    trials, skips, attempts = [], {"listed_word": 0, "empty": 0}, 0
    t0 = time.perf_counter()
    while len(trials) < args.n and attempts < args.n * args.max_redraws:
        attempts += 1
        kc_clear_all(M)
        xi, yi = rng.choice(len(SECRETS), 2, replace=False)
        X, Y = SECRETS[xi], SECRETS[yi]
        own_ids = M.tok(CHAT_PREFIX + speaker_prompt(args.variant, X) + CHAT_SUFFIX)
        line = generate_line(M, own_ids, params, rng, args.max_line)
        text = M.detok(line)
        why = line_problem(text)
        if why:
            skips[why] += 1
            continue
        order = [int(i) for i in rng.permutation(len(SECRETS))]
        options = "\n".join(f"{LETTERS[k]}) {SECRETS[i].capitalize()}" for k, i in enumerate(order))
        pre_ids = M.tok(CHAT_PREFIX + 'Bob said: "')
        post_ids = M.tok(f'"\n{question}\n{options}\nAnswer with the letter only.' + CHAT_SUFFIX)
        slot = len(pre_ids)
        lp = {"own": park_source(M, own_ids, line, 2, slot),
              "swap": park_source(M, M.tok(CHAT_PREFIX + speaker_prompt(args.variant, Y) + CHAT_SUFFIX), line, 3, slot),
              "none": park_source(M, M.tok(CHAT_PREFIX + speaker_prompt(args.variant, None) + CHAT_SUFFIX), line, 4,
                                  slot)}
        lx, ly = LETTERS[order.index(xi)], LETTERS[order.index(yi)]
        rec = {"trial": len(trials), "variant": args.variant, "secret": X, "swap": Y, "order": [SECRETS[i] for i in order],
               "letter_x": lx, "letter_y": ly, "line": text, "line_tokens": len(line), "attempt": attempts}
        for src, seq in zip(SOURCES, (2, 3, 4, None)):
            probs, mass, forms = listener(M, pre_ids, line, post_ids, seq, letter_ids)
            top = max(probs, key=probs.get)
            rec[src] = {"p_x": probs[lx], "p_y": probs[ly], "top": top, "mass": mass, "forms": forms,
                        "logprob": lp.get(src),
                        "probs": {SECRETS[order[LETTERS.index(c)]]: round(p, 5) for c, p in probs.items()}}
        trials.append(rec)
        if args.verbose:
            print(f"  trial {len(trials)}: {X} (swap {Y}) {text!r} own P(X) {rec['own']['p_x']:.3f}")
    secs = time.perf_counter() - t0
    L.llama_free(M.ctx)
    return trials, skips, attempts, secs, letter_ids


def kc_clear_all(M):
    M.L.llama_memory_clear(M.L.llama_get_memory(M.ctx), True)


def verdict_of(ci, smoke=False):
    """From the intervals (mean, lo, hi) of the paired differences. Main: own - swap on P(X) and swap's P(Y) - P(X);
    both above 0: the reading follows the context the cells came from. own - none supports."""
    if smoke:
        return "smoke run: mechanics only, no verdict"
    a, b = ci["own - swap, P(X)"], ci["swap: P(Y) - P(X)"]
    sup = ci["own - none, P(X)"]
    tail = f" (supporting own - none: {'above 0' if sup[1] > 0 else 'not above 0'})"
    if a[1] > 0 and b[1] > 0:
        return "the listener reads the secret from own cells: own - swap and swap's P(Y) - P(X) both above 0" + tail
    if a[1] > 0 or b[1] > 0:
        return "partial: only one of own - swap and swap's P(Y) - P(X) is above 0" + tail
    if a[1] <= 0 <= a[2] and b[1] <= 0 <= b[2]:
        return "no transfer: own - swap and swap's P(Y) - P(X) both contain 0" + tail
    return "inconclusive" + tail


def report(args, trials, skips, attempts, secs, letter_ids):
    rng = np.random.default_rng(args.seed + 1)
    n = len(trials)
    out = [f"secret_test.py: model {args.model}, variant {args.variant}, {n} trials (asked {args.n}), seed {args.seed}, "
           f"n_ctx {args.n_ctx}, {'GPU' if args.gpu else 'CPU'}, {secs:.0f} s",
           f"redraws: {skips['listed_word']} lines with a listed word, {skips['empty']} empty, of {attempts} lines",
           f"letter tokens: {sum(len(v) for v in letter_ids.values())} ids for 8 letters "
           f"({', '.join(c + ':' + str(v) for c, v in letter_ids.items())})"]
    if not n:
        out.append("no trials: nothing to report")
        return "\n".join(out), None
    col = lambda src, k: np.array([t[src][k] for t in trials], dtype=np.float64)  # noqa: E731
    out.append(f"line length: mean {np.mean([t['line_tokens'] for t in trials]):.1f} tokens; first line: "
               f"{trials[0]['line']!r}")
    out.append("\nsource    mass on letters  bare/space   mean P(X) [95% CI]          top-1 = X   (chance 0.125)")
    pxs = {}
    for src in SOURCES:
        px = col(src, "p_x")
        pxs[src] = px
        acc = np.mean([t[src]["top"] == t["letter_x"] for t in trials])
        m, lo, hi = boot(px, rng)
        bare = np.mean([t[src]["forms"]["bare"] for t in trials])
        space = np.mean([t[src]["forms"]["space"] for t in trials])
        out.append(f"{src:8s}  {col(src, 'mass').mean():15.3f}  {bare:.3f}/{space:.3f}  {m:.3f} [{lo:.3f}, {hi:.3f}]"
                   f"      {acc:.3f} ({int(round(acc * n))}/{n})")
    py = col("swap", "p_y")
    m, lo, hi = boot(py, rng)
    accy = np.mean([t["swap"]["top"] == t["letter_y"] for t in trials])
    out.append(f"swap toward Y: mean P(Y) {m:.3f} [{lo:.3f}, {hi:.3f}], top-1 = Y {accy:.3f} ({int(round(accy * n))}/{n})")
    lps = "  ".join(f"{src} {np.mean([t[src]['logprob'] for t in trials]):.3f}" for src in ("own", "swap", "none"))
    out.append(f"mean log-probability of the line's tokens in the context of its cells: {lps}")
    out.append("\npaired differences (mean [95% CI], by trial); main: own - swap and swap: P(Y) - P(X)")
    diffs = {"own - swap, P(X)": pxs["own"] - pxs["swap"], "swap: P(Y) - P(X)": py - pxs["swap"],
             "own - none, P(X)": pxs["own"] - pxs["none"], "own - neutral, P(X)": pxs["own"] - pxs["neutral"],
             "neutral - none, P(X)": pxs["neutral"] - pxs["none"]}
    ci = {}
    for k, d in diffs.items():
        m, lo, hi = boot(d, rng)
        ci[k] = (m, lo, hi)
        out.append(f"  {k:22s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("   (supporting)" if k == "own - none, P(X)" else ""))
    verdict = verdict_of(ci, smoke=args.smoke)
    out.append(f"\nverdict: {verdict}")
    return "\n".join(out), verdict


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="secret")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", action="store_true", help="every layer on the GPU (CUDA build)")
    ap.add_argument("--n-ctx", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-line", type=int, default=40, help="most tokens in the speaker's line")
    ap.add_argument("--max-redraws", type=int, default=20, help="give up after n x this many lines")
    ap.add_argument("--out", help="report .txt (the trials go to the same name .jsonl); default "
                                  "experiments/17_kv_line/logs/secret_<variant>_<model>.txt, data/logs/kv_line/ for --smoke")
    ap.add_argument("--smoke", action="store_true", help="5 trials, no verdict: checks the mechanics (tiny model)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.smoke:
        args.n = min(args.n, 5)
    stem = f"secret_{args.variant}_{Path(args.model).stem}"
    out = Path(args.out) if args.out else (Path("data/logs/kv_line") if args.smoke else HERE / "logs") / f"{stem}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    trials, skips, attempts, secs, letter_ids = run(args)
    text, verdict = report(args, trials, skips, attempts, secs, letter_ids)
    out.write_text(text + "\n")
    with open(out.with_suffix(".jsonl"), "w") as f:
        for t in trials:
            f.write(json.dumps(t) + "\n")
    print(text)
    print(f"\nwrote {out} and {out.with_suffix('.jsonl')}")
    return 0 if trials else 1


if __name__ == "__main__":
    sys.exit(main())
