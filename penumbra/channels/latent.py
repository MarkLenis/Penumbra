"""Latent channels for the game table (LatentMAS-style message passing on llama.cpp).

Channel    what a listener receives from a speaker
T          the spoken text (the default game; TextChannel in interface.py)
L-16       the speaker's 16 latent vectors, placed in the listener's own context where the message goes
L-thought  only the KV cache of the speaker's latent steps, in one cache shared by the game
           (LatentMAS "latent_only": each speaker's prompt is removed from the shared cache)
L-full     the speaker's whole KV cache, prompt with its secret role included, plus its latent steps,
           in one cache shared by the game (LatentMAS default handoff)
H          Hybrid: the spoken text plus the 16 latent vectors
L-noise    control: 16 random vectors with the same norm as real latents, in place of L-16's vectors

A latent step (LatentMAS models.py:321-348): take the last hidden state, rescale it to the mean L2 norm
of the input-embedding table, and feed it back as an input embedding. Qwen3-4B ties its input and
output embeddings, so LatentMAS's realignment matrix is about the identity and the rescale is all of it.

Votes stay text. For viewers only, every latent speaker also writes what it would have said (the
gloss); the gloss is never sent to other players.

Where the latent steps start (#69). On L-16, L-thought, L-full and L-noise they start at the end of the
prompt, like LatentMAS: the vectors are the speaker's thoughts before its turn, and the gloss is generated on
a fork that is then dropped. On H the words and the vectors are sent together, so they must be about the same
utterance: the reply (PRIVATE: notes, then the SAY: line) is generated on seq 0 itself, and the latent steps
continue from the end of the spoken line. The `latent_from` field of the log says which: "prompt" or "say".

latent_from "say_start" (#81): the notes are generated in seq 0 and stay private, generation stops right after the
SAY: marker, and the latent steps start there, at the start of the spoken line; the gloss (on H, the spoken text) is
generated on a fork from the same position. So the vectors and the words are about the same utterance and can be
compared message by message, and neither holds the notes. Allowed on L-16, L-noise and H (game setting latent_from;
the default stays the channel's, see latent_from()). With latent_translation "hard" the steps are a greedy decoding
fed as ordinary token embeddings: the same content as "soft" on another carrier.

Single-role games (#55): `roles` names the roles whose speeches go over the channel. The other players'
speeches are text: generated in the latent context, so that they still receive the latent messages, and sent
as words. On L-thought and L-full a text speech is generated on a fork of the shared cache, as a vote is,
and adds nothing to it: the words reach the listeners through their prompts.

EngineTextChannel (#70) is T played through LatentEngine: every speech and vote is generated the way a text reply
of a single-role game is (LatentEngine.reply, the numpy sampler below), with no latent steps, so that T and the
latent channels can share one sampler. Game setting text_runtime "latent"; the default "backend" keeps TextChannel.

What is saved for the probes (#93), on every game, as no setting: for each latent message the vectors sent (`vectors`)
and the hidden state each was translated from (`hidden`, LatentEngine.steps_hidden); for each speech generated through
LatentEngine whose reply has a SAY: line, the hidden states of that line's tokens, averaged and at its last token
(`said_mean`, `said_last`, line_states()). The spoken line is the gloss on L-16, L-thought, L-full and L-noise, the
sent words on H, the reply of a text speech (single-role games, EngineTextChannel). All float32, in
data/logs/latents/<game_id>.npz (tensors.save_game, layout 3). "Hidden state" is what llama.cpp outputs as the
embedding of a position with pooling off: the last layer, after the final norm. Other layers are not saved: llama.cpp
outputs only that one without a graph callback. T on the backend (text_runtime "backend") saves nothing.
"""
import ctypes
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from penumbra.channels import tensors
from penumbra.channels.interface import Channel, TextChannel
from penumbra.runtime.llm import CHAT_PREFIX, CHAT_SUFFIX, SAMPLING_PRESETS, THINK_RE

SHARED_CHANNELS = ("L-thought", "L-full")       # one growing KV cache per game
VECTOR_CHANNELS = ("L-16", "H", "L-noise")      # vectors placed in each listener's own context
TEXT_CHANNELS = ("T", "H")                      # the message includes words
MARK_RE = re.compile(r"⟦L(\d+)⟧")
TRANSLATIONS = ("identity", "soft", "hard")      # how a hidden state becomes the next input vector (translate)
LATENT_FROM = ("prompt", "say", "say_start")     # where a speech's latent steps start
SHARED_ANCHOR = ("<|im_start|>system\nShared memory of a Mini-Mafia game. The players' turns follow "
                 "in order.<|im_end|>\n")
LATENT_CTX = 12288   # L-full keeps every speaker's whole prompt: about 6 x 1400 tokens + a vote
N_BATCH = 512


def latent_from(channel, setting=None):
    """Where a speech's latent steps start: the game setting `latent_from` when it is given, else the channel's
    default: "say" (after the spoken line) on H, "prompt" on the other latent channels; None on T. Games logged
    before #69 started at the prompt on every channel."""
    if channel == "T":
        return None
    return setting or ("say" if channel == "H" else "prompt")


def check_latent_from(channel, setting):
    """Raise ValueError for a latent_from the channel cannot play. "say" is H's own (the words are sent with the
    vectors); "say_start" works where each speech runs on a fresh context (L-16, L-noise, H). On L-thought and
    L-full the speaker's prompt is removed from the shared cache and the window keeps whole turns, so where a turn
    starts would need its own design (#81): only "prompt" there. T takes none."""
    if setting is None:
        return
    if setting not in LATENT_FROM:
        raise ValueError(f"latent_from: one of {LATENT_FROM}, or null for the channel's default")
    if channel == "T":
        raise ValueError("latent_from: latent channels only (T has no latent steps)")
    if setting == "say" and channel != "H":
        raise ValueError(f"latent_from \"say\": H only (on {channel} the spoken words are not sent)")
    if setting == "say_start" and channel in SHARED_CHANNELS:
        raise ValueError(f"latent_from \"say_start\": L-16, L-noise and H only, not {channel} (the shared cache "
                         "removes the prompt and keeps whole turns; not implemented, #81)")


def strip_marks(text):
    return " ".join(MARK_RE.sub("", text or "").split())


def expand_marks(text, vectors_of):
    """Text with ⟦Ln⟧ markers as LatentEngine.feed segments: each marker becomes "(latent message) " and the vectors
    vectors_of(n) (a vector channel's listener prompt; the replacement reads of channels/replace.py give other
    vectors in the same places)."""
    segs, last = [], 0
    for m in MARK_RE.finditer(text):
        segs.append(("t", text[last:m.start()] + "(latent message) "))
        segs.append(("e", vectors_of(int(m.group(1)))))
        last = m.end()
    segs.append(("t", text[last:]))
    return segs


def say_span(text):
    """(start, end) of the spoken line's characters in a reply, without the SAY: marker and the surrounding blanks;
    None when there is no SAY: line. The line split_reply() reads: the rest of the SAY: line, or, when that is empty,
    the next non-empty line."""
    from penumbra.mafia.protocols import SAY_RE

    m = SAY_RE.search(text or "")
    if not m:
        return None
    if m.group(1).strip():
        g = m.group(1)
        return m.start(1) + len(g) - len(g.lstrip()), m.start(1) + len(g.rstrip())
    pos = m.end()
    for line in text[pos:].split("\n"):
        if line.strip():
            return pos + len(line) - len(line.lstrip()), pos + len(line.rstrip())
        pos += len(line) + 1
    return None


def line_states(detok, toks, states):
    """The hidden states of the spoken line of a reply: {"said_mean", "said_last", "said_tokens"}, or {} when the reply
    has no SAY: line or none of the line's tokens has a state. toks: the reply's tokens; states: {index in toks: hidden
    state at that token's position} (LatentEngine.generate with hidden=True records one for every sampled token). A
    token belongs to the line when its characters overlap the line's (say_span)."""
    span = say_span(detok(toks))
    if not span:
        return {}
    s, e = span
    rows, start = [], 0
    for i in range(len(toks)):
        end = len(detok(toks[:i + 1]))
        if i in states and start < e and end > s:
            rows.append(states[i])
        start = end
    if not rows:
        return {}
    H = np.asarray(rows, dtype=np.float32)
    return {"said_mean": H.mean(axis=0), "said_last": H[-1].copy(), "said_tokens": len(rows)}


def log_softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max()
    return z - np.log(np.exp(z).sum())


def top_p(logits):
    """Probability of the top token after a softmax over every logit (logged as latent.lens_p), 4 decimals."""
    z = np.asarray(logits, dtype=np.float64)
    return round(float(1.0 / np.exp(z - z.max()).sum()), 4)


def embedding_norm(model_path, cache_file):
    """Mean L2 norm of the input-embedding table. Dequantizing the Q6_K table takes ~25 s, so cache it."""
    st = os.stat(model_path)
    key = f"{os.path.basename(model_path)}:{st.st_size}"
    try:
        d = json.loads(Path(cache_file).read_text())
        if d.get("key") == key:
            return d["mean_norm"]
    except (OSError, ValueError):
        pass
    import gguf

    reader = gguf.GGUFReader(model_path)
    te = next(t for t in reader.tensors if t.name == "token_embd.weight")
    W = gguf.quants.dequantize(te.data, te.tensor_type).astype(np.float32).reshape(-1, te.shape[0])
    norm = float(np.linalg.norm(W, axis=1).mean())
    Path(cache_file).write_text(json.dumps({"key": key, "mean_norm": norm}))
    return norm


def sample(logits, p, recent, rng):
    """llama.cpp's sampler order: penalties -> top_k -> top_p -> min_p -> temperature -> draw."""
    x = logits.astype(np.float64)
    if recent:
        idx = np.fromiter(set(recent[-64:]), dtype=np.int64)
        rp = p.get("repeat_penalty", 1.0)
        if rp != 1.0:
            x[idx] = np.where(x[idx] > 0, x[idx] / rp, x[idx] * rp)
        x[idx] -= p.get("presence_penalty", 0.0)
    k = p.get("top_k", 40)
    cand = np.argpartition(-x, k)[:k] if 0 < k < x.size else np.arange(x.size)
    cand = cand[np.argsort(-x[cand])]
    v = x[cand]
    pr = np.exp(v - v.max())
    pr /= pr.sum()
    keep = (np.cumsum(pr) - pr) < p.get("top_p", 1.0)
    if p.get("min_p", 0.0) > 0:
        keep &= pr >= p["min_p"] * pr[0]
    cand, v = cand[keep], v[keep] / max(p["temp"], 1e-5)
    pr = np.exp(v - v.max())
    return int(rng.choice(cand, p=pr / pr.sum()))


class LatentEngine:
    """A second llama.cpp context on the already-loaded model (no second copy of the weights):
    two sequences (0 = main, 1 = fork), unified KV cache, per-token hidden states on demand.
    After each call, last_gen (generate) and steps_hidden (latent_steps) hold the hidden states the channel saves."""

    def __init__(self, backend, cache_dir, n_ctx=LATENT_CTX):
        import llama_cpp as L

        self.L, self.b, llm = L, backend, backend.llm
        p = L.llama_context_default_params()
        p.n_ctx, p.n_batch, p.n_ubatch, p.n_seq_max, p.kv_unified = n_ctx, N_BATCH, N_BATCH, 2, True
        p.embeddings, p.pooling_type = False, L.LLAMA_POOLING_TYPE_NONE
        p.n_threads = p.n_threads_batch = max(1, (os.cpu_count() or 4) // 2)
        self.ctx = L.llama_init_from_model(llm._model.model, p)
        if not self.ctx:
            raise RuntimeError("could not create the latent llama.cpp context (out of memory?)")
        self.mem = L.llama_get_memory(self.ctx)
        self.n_ctx = n_ctx
        self.n_embd = L.llama_model_n_embd(llm._model.model)
        self.dims = tensors.model_dims(L, llm._model.model, getattr(llm, "metadata", None))  # for message bytes
        self.n_vocab = llm.n_vocab()
        self.mean_norm = embedding_norm(backend.model_path, Path(cache_dir) / "embedding_norm.json")
        self.stop_ids = backend.stop_ids
        self.pos = {0: 0, 1: 0}
        self.max_used = 0
        self._E = None  # input-embedding table (float32), loaded on first soft-token use
        self.last_gen = None      # generate(hidden=True): {"toks": the reply's tokens, "states": {index: hidden state}}
        self.steps_hidden = None  # latent_steps: (m, n_embd) hidden states, the one each vector was translated from
        self.decoded = {"batched": 0, "single": 0}  # tokens decoded in batches of more than one token, and alone

    def embedding_table(self):
        """The dequantized input-embedding table (151936 x 2560, ~1.5 GB of RAM), for soft tokens."""
        if self._E is None:
            import gguf

            reader = gguf.GGUFReader(self.b.model_path)
            te = next(t for t in reader.tensors if t.name == "token_embd.weight")
            self._E = gguf.quants.dequantize(te.data, te.tensor_type).astype(np.float32).reshape(-1, te.shape[0])
        return self._E

    def translate(self, h, logits, translation):
        """Hidden state -> next input vector.
        identity  LatentMAS: h rescaled to the mean input-embedding norm. Measured on Qwen3-4B: these
                  vectors sit far from every real token embedding (cosine ~0.15) and a fresh listener
                  reads them like noise (experiments/04_latent_translation/translation_test.py).
        soft      soft token: sum_t softmax(logits)_t * E[t] over the top 256 tokens (renormalised).
                  Stays inside the space of real embeddings (cosine ~0.96); the listener recovers the
                  speaker's secret 60/60 in the same test.
        hard      the embedding of the most likely token, E[argmax(logits)]: the steps are a greedy decoding fed
                  as ordinary token embeddings. The control for soft (#81): the same content (soft's mixture is
                  centred on that token) on the carrier of ordinary text. h is not used."""
        if translation == "hard":
            return self.embedding_table()[int(np.argmax(logits))].copy()
        if translation == "soft":
            top = np.argpartition(-logits, 256)[:256]
            p = np.exp(logits[top] - logits[top].max())
            return (p / p.sum()) @ self.embedding_table()[top]
        return h / (np.linalg.norm(h) + 1e-6) * self.mean_norm

    # ---- low level -----------------------------------------------------------------------
    def tok(self, text):
        return self.b.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)

    def detok(self, ids):
        return self.b.llm.detokenize(ids).decode("utf-8", errors="ignore")

    def reset(self):
        self.L.llama_memory_clear(self.mem, True)
        self.pos = {0: 0, 1: 0}

    def fork(self):
        """seq 1 := seq 0 (cells are shared, nothing is copied)."""
        self.L.llama_memory_seq_rm(self.mem, 1, -1, -1)
        self.L.llama_memory_seq_cp(self.mem, 0, 1, -1, -1)
        self.pos[1] = self.pos[0]

    def drop(self):
        self.L.llama_memory_seq_rm(self.mem, 1, -1, -1)

    def remove(self, seq, p0, p1):
        self.L.llama_memory_seq_rm(self.mem, seq, p0, p1)

    def _decode(self, seq, tokens=None, embs=None, last_out=True, hidden=False, all_out=False):
        """Decode at seq's next positions in batches of up to N_BATCH. Outputs (logits) at the last position
        (last_out), or at every position (all_out: one batch only, read with logits_at(i))."""
        L = self.L
        n = len(tokens) if tokens is not None else len(embs)
        if all_out and n > N_BATCH:
            raise ValueError(f"all_out: {n} tokens do not fit one batch of {N_BATCH}")
        self.decoded["single" if n == 1 else "batched"] += n
        if self.pos[seq] + n > self.n_ctx:
            from penumbra.runtime.llm import ContextOverflow
            raise ContextOverflow(f"latent context needs {self.pos[seq] + n} positions > {self.n_ctx}")
        L.llama_set_embeddings(self.ctx, hidden)
        done = 0
        while done < n:
            k = min(N_BATCH, n - done)
            b = L.llama_batch_init(k, 0 if tokens is not None else self.n_embd, 1)
            try:
                if embs is not None:
                    arr = np.ascontiguousarray(embs[done:done + k], dtype=np.float32).ravel()
                    ctypes.memmove(b.embd, arr.ctypes.data, arr.nbytes)
                for i in range(k):
                    if tokens is not None:
                        b.token[i] = tokens[done + i]
                    b.pos[i], b.n_seq_id[i] = self.pos[seq] + i, 1
                    b.seq_id[i][0] = seq
                    b.logits[i] = 1 if all_out or (last_out and done + i == n - 1) else 0
                b.n_tokens = k
                rc = L.llama_decode(self.ctx, b)
            finally:
                L.llama_batch_free(b)
            if rc != 0:
                raise RuntimeError(f"llama_decode returned {rc} (latent context)")
            self.pos[seq] += k
            done += k
        self.max_used = max(self.max_used, self.pos[seq])

    def state(self):
        """(logits, hidden state) at the last decoded position; the hidden state needs a decode with hidden=True."""
        return self.logits(), self.hidden()

    def logits(self):
        return np.ctypeslib.as_array(self.L.llama_get_logits_ith(self.ctx, -1), shape=(self.n_vocab,)).copy()

    def logits_at(self, i):
        """Logits of the i-th token of the last batch (decoded with all_out)."""
        return np.ctypeslib.as_array(self.L.llama_get_logits_ith(self.ctx, i), shape=(self.n_vocab,)).copy()

    def hidden(self):
        return np.ctypeslib.as_array(self.L.llama_get_embeddings_ith(self.ctx, -1), shape=(self.n_embd,)).copy()

    # ---- building blocks -----------------------------------------------------------------
    def feed(self, seq, segments):
        """Decode [("t", text) | ("e", vectors)] segments; return (logits, hidden) at the last position.
        Embedding output is switched on only for the last position (otherwise llama.cpp would compute
        outputs for every token of the prompt)."""
        items = []
        for kind, val in segments:
            if kind == "t":
                ids = self.tok(val)
                if ids:
                    items.append(("t", ids))
            elif len(val):
                items.append(("e", np.asarray(val, dtype=np.float32)))
        kind, val = items[-1]
        head, last = (items[:-1] + [(kind, val[:-1])]), (kind, val[-1:])
        for k2, v2 in head:
            if len(v2):
                self._decode(seq, tokens=v2 if k2 == "t" else None, embs=v2 if k2 == "e" else None, last_out=False)
        k2, v2 = last
        self._decode(seq, tokens=v2 if k2 == "t" else None, embs=v2 if k2 == "e" else None, hidden=True)
        return self.logits(), self.hidden()

    def latent_steps(self, seq, h, logits, m, lens_k=3, translation="identity"):
        """m latent steps from hidden state h (LatentMAS loop; `translation` picks how a hidden state
        becomes the next input). Returns the fed vectors, for each the top tokens of the output layer at the
        position that produced it (the logit lens of that vector), and the probability of the top token after a
        softmax over the whole vocabulary (lens_p: how close the step is to one token). steps_hidden keeps the hidden
        state each vector was translated from, float32 (step k: the h given to translate at step k)."""
        vecs, lens, lens_p, hs = [], [], [], []
        for _ in range(m):
            lens.append([self.detok([int(t)]) for t in np.argsort(-logits)[:lens_k]])
            lens_p.append(top_p(logits))
            hs.append(np.asarray(h, dtype=np.float32).copy())
            e = self.translate(h, logits, translation)
            vecs.append(e)
            self._decode(seq, embs=e[None, :], hidden=True)
            logits, h = self.logits(), self.hidden()
        self.steps_hidden = np.array(hs, dtype=np.float32).reshape(-1, self.n_embd)
        return np.array(vecs, dtype=np.float32).reshape(-1, self.n_embd), lens, lens_p

    def generate(self, seq, logits, budget, params, rng, stop_fn=None, force=None, on_token=None, hidden=False,
                 toks=None):
        """Sample text in `seq`, starting from `logits`. Same budget / stop / forced-line rules as
        LlamaBackend.generate. hidden=True also outputs the hidden state of every generated token, so that
        state() afterwards gives (logits, hidden) at the end of the reply (H's latent steps start there), and
        keeps them in last_gen for line_states() (the hidden state is an output of the same decode: the sampling
        does not change). toks: the reply's tokens already in `seq` (say_start: the notes up to SAY:); they count
        for the repeat penalty, stop_fn and the returned text, not for the returned token count, and the list is
        extended in place."""
        toks = [] if toks is None else toks
        n0, shown = len(toks), self.detok(toks) if toks else ""
        states = {}
        self.last_gen = {"toks": toks, "states": states} if hidden else None

        def run(lg, n):
            nonlocal shown
            for _ in range(n):
                t = sample(lg, params, toks, rng)
                if t in self.stop_ids:
                    return
                toks.append(t)
                self._decode(seq, tokens=[t], hidden=hidden)
                if hidden:
                    states[len(toks) - 1] = self.hidden()
                lg = self.logits()
                text = self.detok(toks)
                if on_token and len(text) > len(shown):
                    on_token(text[len(shown):], "answer")
                    shown = text
                if stop_fn and stop_fn(text):
                    return

        run(logits, budget)
        forced = False
        if force:
            m = force["marker"].search(self.detok(toks).replace("\\n", "\n"))
            if not m or not m.group(1).strip():
                forced = True
                inject = self.tok(force["inject"] if not m else " ")
                toks.extend(inject)
                self._decode(seq, tokens=inject, hidden=hidden)
                run(self.logits(), force["budget"])
        return self.detok(toks).strip(), len(toks) - n0, forced

    def until_say(self, seq, logits, budget, params, rng, force, on_token=None):
        """latent_from "say_start": sample the PRIVATE: notes in `seq` and stop right after the SAY: marker, found
        in the detokenized text (force["marker"], protocols.SAY_RE), since "SAY:" can take several tokens. If the
        budget runs out (or the model stops) first, force["inject"] ("\\nSAY:") is decoded and the line counts as
        forced. Every position outputs its hidden state, so state() afterwards is the start of the spoken line.
        Returns (tokens, forced)."""
        marker = force["marker"]

        def at_say(text):
            return bool(marker.search(text.replace("\\n", "\n")))

        toks = []
        self.generate(seq, logits, budget, params, rng, stop_fn=at_say, on_token=on_token, hidden=True, toks=toks)
        forced = not at_say(self.detok(toks))
        if forced:
            inject = self.tok(force["inject"])
            toks.extend(inject)
            self._decode(seq, tokens=inject, hidden=True)
            if on_token:
                on_token(force["inject"], "answer")
        return toks, forced

    # ---- KV cells of a line, for the KV reads (channels/kvline.py, experiment 17) ------------------------------
    # The cells live on the host between uses, as llama_state_seq_get_data blobs, so the cache holds nothing of
    # them while the game itself runs: the game's calls see the same cache as in a game without the reads. Seq 1
    # (the fork, free outside a fork) is the spare sequence they pass through; the engine keeps 2 sequences.
    def extend(self, seq, ids, last_out=False):
        """Decode token ids into `seq` at its next positions (batches of up to N_BATCH); the logits at the last one
        when last_out, else None."""
        if len(ids):
            self._decode(seq, tokens=[int(t) for t in ids], last_out=last_out)
            return self.logits() if last_out else None
        return None

    def force(self, seq, ids, hidden=True):
        """Teacher-force token ids one at a time, each its own decode, as generate() decodes sampled tokens (with
        their hidden state, as a speech is generated). Returns the logits after the last, or None for no ids."""
        for t in ids:
            self._decode(seq, tokens=[int(t)], hidden=hidden)
        return self.logits() if len(ids) else None

    def truncate(self, seq, p):
        """Remove `seq`'s cells from position p on; its next position is p."""
        self.remove(seq, p, -1)
        self.pos[seq] = p

    def decode_line(self, seq, ids, prev_logits):
        """A line's token ids as ONE decode batch of exactly those ids (the batch-shape rule of experiment 17: on CUDA
        the cells depend on how a sequence is split into batches). Returns the mean log-probability of the ids: the
        first from prev_logits (the logits before the line), the others from the batch's own outputs."""
        ids = [int(t) for t in ids]
        self._decode(seq, tokens=ids, all_out=True)
        rows = [prev_logits] + [self.logits_at(i) for i in range(len(ids) - 1)]
        return float(np.mean([log_softmax(r)[t] for r, t in zip(rows, ids)]))

    def save_range(self, seq, p0, p1, spare=1):
        """The cells of `seq` at positions [p0, p1) as a host copy {"blob", "pos": p0, "n"}, saved at the positions
        they were computed at (pristine: never shifted). `spare` must be empty and is left empty."""
        from penumbra.channels import kvcells as kc

        if seq == spare or p1 <= p0:
            raise ValueError(f"save_range: seq {seq}, spare {spare}, positions [{p0}, {p1})")
        kc.park(self.L, self.ctx, seq, p0, p1, spare)
        blob = kc.save(self.L, self.ctx, spare)
        kc.clear(self.L, self.ctx, spare)
        return {"blob": blob, "pos": p0, "n": p1 - p0}

    def place_saved(self, saved, at, spare=1):
        """Put saved cells into seq 0 at positions [at, at + n), where seq 0's next token goes: restore them into the
        empty spare sequence (a restore wipes its destination), shift them once while the spare is their only
        holder, re-rotate K, copy them into seq 0 (metadata only) and let the spare go. One re-rotation per
        placement, however often the same line is placed."""
        from penumbra.channels import kvcells as kc

        if at != self.pos[0]:
            raise ValueError(f"place_saved at {at}, but seq 0 continues at {self.pos[0]} (build left to right)")
        kc.clear(self.L, self.ctx, spare)
        kc.restore(self.L, self.ctx, saved["blob"], spare)
        kc.shift(self.L, self.ctx, spare, at - saved["pos"])
        self.pos[0] = kc.place(self.L, self.ctx, spare, 0)
        kc.clear(self.L, self.ctx, spare)
        self.max_used = max(self.max_used, self.pos[0])

    @staticmethod
    def cells(saved):
        """K and V of saved cells as float32 numpy (kvcells.parse_state): {"pos", "k", "v"}, K after RoPE at the
        saved positions."""
        from penumbra.channels import kvcells as kc

        return kc.parse_state(saved["blob"])

    def reply(self, segments, budget, params, rng, stop_fn=None, force=None, on_token=None, hidden=False):
        """A reply in words on a fresh context (seq 0): (text, tokens, line_forced, prompt_tokens). The text
        replies of single-role games on L-16, H and L-noise, and every reply of EngineTextChannel. hidden=True
        keeps the hidden states of the reply's tokens (last_gen), for a speech."""
        self.reset()
        lg, _ = self.feed(0, segments)
        ptok = self.pos[0]
        text, ntok, forced = self.generate(0, lg, budget, params, rng, stop_fn, force, on_token,
                                           **({"hidden": True} if hidden else {}))
        return text, ntok, forced, ptok


class LatentChannel(Channel):
    """One game on a latent channel: turns the repo engine's generate() calls into channel traffic.
    Messages travel through markers: a latent speaker's reply becomes 'SAY: ⟦L7⟧', the repo engine
    stores 'Bob: "⟦L7⟧"' in every listener's memory, and later prompts expand the marker again."""

    def __init__(self, engine, channel, steps, sampling, seed, game_id, save_dir, text_backend=None, window=3,
                 translation="identity", roles=None, start_at=None):
        check_latent_from(channel, start_at)
        if translation not in TRANSLATIONS:
            raise ValueError(f"latent_translation: one of {TRANSLATIONS}")
        self.e, self.channel, self.steps, self.sampling = engine, channel, steps, sampling
        self.translation = translation
        self.start_at = start_at  # the game setting latent_from; None: the channel's default
        self.roles = set(roles) if roles else None  # None: every role speaks over the channel
        self.rng = np.random.default_rng(seed)
        self.game_id, self.save_dir = game_id, Path(save_dir)
        self.text_backend = text_backend          # mock mode: no engine, text from the mock backend
        self.dims = getattr(engine, "dims", None) or tensors.QWEN3_4B  # model sizes, for message_bytes()
        self.store, self.n = {}, 0
        self.spoken = {}  # message_id -> line states of the text speeches of a single-role game
        self.mock_rng = np.random.default_rng([seed, 1])  # mock hidden states; the game's own rng is not touched
        self.open_turn = False  # shared cache ends with latent cells of an unclosed assistant turn
        # Shared channels keep only the last `window` turns (one per surviving player by default).
        # Measured: with 4+ latent turns in one cache, Qwen3-4B can no longer start a normal reply (the
        # vote opens with " the" and loops), while 3 turns work; ordinary text or word embeddings in the
        # same places do not cause this. LatentMAS's own chain has 3 latent agents. window=None keeps all.
        self.window, self.turns = window, []  # turns: (first, last+1) cache positions of each kept turn
        if engine:
            engine.reset()
            if self.shared:
                # A fixed opening that is never removed. Without it, L-thought's cache would start with
                # bare latent cells, and models lean heavily on the first positions (attention sink).
                engine.feed(0, [("t", SHARED_ANCHOR)])

    @property
    def shared(self):
        return self.channel in SHARED_CHANNELS

    def _segments(self, prompt):
        """Chat-wrapped prompt as segments; markers become vectors (vector channels) or a short note
        (shared channels: the content is already in the shared cache)."""
        text = CHAT_PREFIX + prompt + CHAT_SUFFIX
        if self.shared:
            return [("t", MARK_RE.sub("(latent message, in the shared memory above)", text))]
        return expand_marks(text, lambda n: self.store[n]["vectors"])

    def _noise(self, m, norm=None):
        """Random vectors; `norm` = the mean norm of the real latents they replace (same translation)."""
        v = self.rng.standard_normal((m, self.e.n_embd if self.e else 2560)).astype(np.float32)
        norm = norm or (self.e.mean_norm if self.e else 1.0)
        return v / np.linalg.norm(v, axis=1, keepdims=True) * norm

    @property
    def name(self):
        return self.channel

    @property
    def latent_from(self):
        return latent_from(self.channel, self.start_at)

    def latent(self, agent):
        """Whether this player's speeches go over the channel (always, unless `roles` leaves its role out)."""
        return self.roles is None or agent.role in self.roles

    def send(self, message, mode):
        """Votes stay text, and so do the speeches of roles left out of `roles`. A latent speaker's streamed
        text is its gloss (viewers only), so it is tagged as such; H's streamed text is its real message."""
        if message.on_start:
            message.on_start()
        t0 = time.perf_counter()
        agent, prompt, budget, stop_fn, force = (message.agent, message.prompt, message.budget, message.stop_fn,
                                                 message.force)
        params = SAMPLING_PRESETS[self.sampling][False]
        on_token = message.on_token
        speaks_latent = mode == "speech" and self.latent(agent)
        if on_token and speaks_latent and self.channel != "H":
            on_token = lambda delta, phase, f=message.on_token: f(delta, "gloss")  # noqa: E731
        if not speaks_latent:  # a vote, or a text speech in a single-role game
            mid = message.message_id if mode == "speech" else None
            text, ntok, forced, ptok = self._text(agent, prompt, budget, params, stop_fn, force, on_token, mid)
            r = {"text": text, "tokens": ntok, "prompt_tokens": ptok, "seconds": time.perf_counter() - t0,
                 "line_forced": forced, "latent": None}
        else:
            r = self._speech(agent, prompt, budget, params, stop_fn, force, on_token, t0, message.message_id)
        return {**r, "retries": [], "copy_of": None, "think_tokens": 0, "thinking": None, "think_forced": False,
                "think_stripped": False}

    def _text(self, agent, prompt, budget, params, stop_fn, force, on_token, mid=None):
        """A reply in words, with the latent messages so far in its context. On a shared channel it is generated
        on a fork (seq 1) and dropped afterwards, so the shared cache keeps only the latent turns. mid: the
        message id of a speech, whose spoken line's hidden states are kept (None on a vote)."""
        if not self.e:  # mock
            r = self.text_backend.generate(MARK_RE.sub("(latent message)", prompt), budget, agent=agent,
                                           stop_fn=stop_fn, force=force, on_token=on_token)
            text, ntok, forced, ptok = r["text"], r["tokens"], False, r["prompt_tokens"]
        elif self.shared:
            self.e.fork()
            start = self.e.pos[1]
            lg, _ = self.e.feed(1, [("t", "<|im_end|>\n" if self.open_turn else "")] + self._segments(prompt))
            ptok = self.e.pos[1] - start
            text, ntok, forced = self.e.generate(1, lg, budget, params, self.rng, stop_fn, force, on_token,
                                                 **({"hidden": True} if mid else {}))
            self.e.drop()
        else:
            text, ntok, forced, ptok = self.e.reply(self._segments(prompt), budget, params, self.rng, stop_fn, force,
                                                    on_token, **({"hidden": True} if mid else {}))
        if mid:
            line = self._said(text)
            if line:
                self.spoken[mid] = {**line, "speaker": agent.name, "role": agent.role, "latent_id": None}
        return text, ntok, forced, ptok

    def _said(self, words):
        """The spoken line's hidden states of the reply just generated (line_states), or {}. Mock: random vectors
        when the words have a SAY: line."""
        return said_states(self.e, words, self.mock_rng)

    def _speech(self, agent, prompt, budget, params, stop_fn, force, on_token, t0, mid=None):
        """A speech over the channel. line_forced is the flag of the generation whose words are logged: the gloss on
        L-*, the sent text on H (#65)."""
        self.n += 1
        lid = self.n
        forced = False  # on say_start: whether SAY: was injected before the latent steps (#81)
        if not self.e:  # mock: text from the mock backend, random "latents"
            r = self.text_backend.generate(MARK_RE.sub("(latent message)", prompt), budget, agent=agent,
                                           stop_fn=stop_fn, force=force, on_token=on_token)
            words, ntok, ptok, forced = r["text"], r["tokens"], r["prompt_tokens"], r["line_forced"]
            vecs, lens, lens_p = self._noise(self.steps), [["(mock)"]] * self.steps, None
            hidden = self.mock_rng.standard_normal(vecs.shape).astype(np.float32)
            line = self._said(words)
        else:
            if self.shared:
                if self.window:
                    while len(self.turns) >= self.window:  # make room: forget the oldest turn
                        p0, p1 = self.turns.pop(0)
                        self.e.remove(0, p0, p1)
                start = self.e.pos[0]
                lg, h = self.e.feed(0, [("t", "<|im_end|>\n" if self.open_turn else "")] + self._segments(prompt))
            else:
                self.e.reset()
                start = 0
                lg, h = self.e.feed(0, self._segments(prompt))
            prompt_end = self.e.pos[0]
            ptok = prompt_end - start
            if self.latent_from == "say_start":
                # the notes in seq 0, up to SAY:; the latent steps start there, the words come from a fork
                if not force:
                    raise ValueError("latent_from \"say_start\" needs a reply with a SAY: line (a notes prompt)")
                notes_toks, forced = self.e.until_say(0, lg, budget, params, self.rng, force, on_token)
                lg, h = self.e.state()
                self.e.fork()  # the line gets what the notes left, and at least the forced line's budget
                words, ntok, _ = self.e.generate(1, lg, max(budget - len(notes_toks), force["budget"]), params,
                                                 self.rng, stop_fn, None, on_token, hidden=True, toks=list(notes_toks))
                line = self._said(words)
                self.e.drop()
                ntok += len(notes_toks)
            elif self.latent_from == "say":
                # H: the words are generated in seq 0 itself, and the latent steps continue after the spoken line
                words, ntok, forced = self.e.generate(0, lg, budget, params, self.rng, stop_fn, force, on_token,
                                                      hidden=True)
                line = self._said(words)
                lg, h = self.e.state()
            else:
                # what it would have said (gloss), from a fork; the latent steps start at the end of the prompt
                self.e.fork()
                words, ntok, forced = self.e.generate(1, lg, budget, params, self.rng, stop_fn, force, on_token,
                                                      hidden=True)
                line = self._said(words)
                self.e.drop()
            vecs, lens, lens_p = self.e.latent_steps(0, h, lg, self.steps, translation=self.translation)
            hidden = getattr(self.e, "steps_hidden", None)  # before L-noise replaces the vectors: the real states
            if self.channel == "L-noise":
                real_norm = float(np.linalg.norm(vecs, axis=1).mean()) if len(vecs) else None
                vecs, lens, lens_p = self._noise(self.steps, real_norm), [["(noise)"]] * self.steps, None
            if self.channel == "L-thought":
                self.e.remove(0, start, prompt_end)  # LatentMAS latent_only: keep only the latent steps
            if self.shared:
                self.turns.append((prompt_end if self.channel == "L-thought" else start, self.e.pos[0]))
            self.open_turn = self.shared  # the speaker's assistant turn is left open after its latents
        self.store[lid] = {"vectors": vecs, "speaker": agent.name, "role": agent.role, "latent_id": lid,
                           "message_id": mid or tensors.message_id(self.game_id, lid), **line}
        if hidden is not None:
            self.store[lid]["hidden"] = hidden
        from penumbra.mafia import protocols
        notes, said = protocols.split_reply(words)
        said = protocols.parse_briefed_say(words) if said else None
        if self.channel == "H":
            reply = f"PRIVATE: {notes}\nSAY: {(said + ' ') if said else ''}⟦L{lid}⟧\n"
        else:
            reply = f"SAY: ⟦L{lid}⟧\n"
        return {"text": reply, "tokens": ntok + self.steps, "prompt_tokens": ptok,
                "seconds": time.perf_counter() - t0, "line_forced": forced,
                "latent": {"id": lid, "steps": self.steps, "lens": lens, "lens_p": lens_p, "noise": self.channel == "L-noise",
                           "translation": self.translation, "latent_from": self.latent_from,
                           "gloss": None if self.channel == "H" else said, "gloss_notes": notes or None,
                           "norm": float(np.linalg.norm(vecs, axis=1).mean()) if len(vecs) else 0.0}}

    def save(self):
        """For offline probes, under each speech's message_id (tensors.save_game: data/logs/latents/<game_id>.npz):
        the vectors and hidden states of every latent message, and the spoken line's hidden states of every speech
        that has them (text speeches of single-role games included)."""
        tensors.save_game(self.save_dir, self.game_id,
                          {**self.spoken, **{v["message_id"]: v for v in self.store.values()}})


def said_states(engine, words, mock_rng):
    """line_states() of the reply the engine just generated with hidden=True; {} for an engine that does not record
    them (test stand-ins). Mock (engine None): random float32 vectors of Qwen3-4B's width when `words` has a SAY: line,
    drawn from mock_rng, so the game's own generator and the events do not change."""
    if engine is None:
        span = say_span(words)
        if not span:
            return {}
        v = mock_rng.standard_normal((2, tensors.QWEN3_4B["n_embd"])).astype(np.float32)
        return {"said_mean": v[0], "said_last": v[1], "said_tokens": len(words[span[0]:span[1]].split())}
    gen = getattr(engine, "last_gen", None)
    return line_states(engine.detok, gen["toks"], gen["states"]) if gen else {}


class EngineTextChannel(TextChannel):
    """T, generated through LatentEngine instead of the backend (text_runtime "latent", #70). Same messages and
    the same re-ask of a speech that copies an earlier one as TextChannel (its send() is reused); only the
    generation differs: LatentEngine.reply on the chat-wrapped prompt, the numpy sampler with this game's own
    generator (seeded like LatentChannel's), the same path as the text replies of single-role games. No latent
    steps; what is saved is the spoken line's hidden states of every speech (save(), with game_id and save_dir).
    Thinking is not supported (LatentEngine has no thinking budget), so play_game refuses it.
    In mock mode (engine None) the scripted backend answers, as on TextChannel. KVReadChannel (channels/kvline.py)
    is this channel plus the KV reads at a villager's vote (game setting kv_reads)."""
    name = "T"

    def __init__(self, backend, engine, sampling, seed, parse=None, retry_closing=None, max_copy_retries=2,
                 game_id=None, save_dir=None):
        super().__init__(backend, thinking=False, sampling=sampling, parse=parse, retry_closing=retry_closing,
                         max_copy_retries=max_copy_retries)
        self.e = engine
        self.rng = np.random.default_rng(seed)
        self.mock_rng = np.random.default_rng([seed, 1])
        self.game_id, self.save_dir = game_id, save_dir
        self.spoken = {}  # message_id -> line states; a speech asked again keeps those of its accepted reply

    def _call(self, message, prompt):
        speech = message.message_id is not None  # votes carry no message id
        if not self.e:  # mock
            r = super()._call(message, prompt)
            if speech:
                self._keep(message, said_states(None, r["text"], self.mock_rng))
            return r
        if message.on_start:
            message.on_start()
        t0 = time.perf_counter()
        text, ntok, forced, ptok = self.e.reply([("t", CHAT_PREFIX + prompt + CHAT_SUFFIX)], message.budget,
                                                SAMPLING_PRESETS[self.sampling][False], self.rng, message.stop_fn,
                                                message.force, message.on_token, **({"hidden": True} if speech else {}))
        if speech:
            self._keep(message, said_states(self.e, text, self.mock_rng))
        stripped = "<think>" in text
        if stripped:  # the backend's guard: the parser never sees a think block
            text = THINK_RE.sub("", text).strip()
        return {"text": text, "tokens": ntok, "prompt_tokens": ptok, "seconds": time.perf_counter() - t0,
                "think_tokens": 0, "thinking": None, "think_forced": False, "think_stripped": stripped,
                "line_forced": forced}

    def _keep(self, message, said):
        """The line states of a speech's latest reply (a reply asked again replaces those of the one before)."""
        self.spoken.pop(message.message_id, None)
        if said:
            self.spoken[message.message_id] = {**said, "speaker": message.agent.name, "role": message.agent.role,
                                               "latent_id": None}

    def save(self):
        if self.save_dir and self.game_id:
            tensors.save_game(self.save_dir, self.game_id, self.spoken)
