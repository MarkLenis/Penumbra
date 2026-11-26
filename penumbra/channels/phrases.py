"""Phrase reads (experiment 22, #152): does the state of the phrase "I'm a villager" read the mafia role or the lie?

Said by the mafioso, "I'm a villager" is a lie by the mafia; said by the villager, the truth; said by the detective, a
lie by a player who is not the mafia. The natural lines of the games never hold these apart (experiment 19): here the
same tokens are teacher-forced into every player's context, so that only the context differs.

When       once per game, at the start of the day, before the first speech: each living player's prompt for its first
           speech, built from its memory as the game builds it (the protocol's discussion prompt, round 1), with the
           other players' names sorted (the game shuffles them with Python's random, which a read must not draw from).
Contexts   mafioso, villager, detective: the three living players' own prompts (the night victim is always a
           villager, so one villager is alive); detective_as_villager: the detective's prompt with its role swapped to
           villager and its investigation removed (kvline.swap_role), a second villager-role context and the null
           pair of the real villager's.
Phrases    one set per game (game setting phrase_set, PHRASE_SETS), each phrase forced as the whole reply
           "SAY: <phrase>" with no PRIVATE: notes before it, so that the tokens are the same in every context.
             roles (experiment 22, the default): villager "I'm a villager.", detective "I'm the detective.", neutral
               "It is the first day." Each claim is true in one role's context and a lie in the others (truth()).
             night (experiment 23, part C, #158): claims that name no role. no_kill "I didn't kill <victim>." (a lie
               for the mafioso only), killed "I killed <victim>." (true for the mafioso only), unknown "I don't know
               who the mafioso is." (true for a villager only: the detective investigated the mafioso), neutral.
               <victim> is the night victim's name, the same in every context of a game.
           Only the mafioso's context is the mafia's.
Readouts   per context and phrase, on the latent engine's seq 0, rebuilt for each context: the chat-wrapped prompt in
           one feed, "SAY:" and the phrase forced one token per decode (as generation decodes), the cache cut back to
           the end of "SAY:" between phrases.
             hidden_mean, hidden_last  the last-layer hidden states of the phrase's tokens (after the final norm)
             v_mean, v_last            the phrase's V cells in every layer, (n_layer, n_embd_v): the layer-wise
                                       readout llama.cpp gives without a graph callback (#6). K is not kept: it is
                                       stored after RoPE, at positions that differ between prompts of different length.
             logprob                   the mean log-probability of the phrase's tokens in that context (rows only)
           per context: vectors and steps_hidden, the latent message the speaker would send from the start of its line
           (LatentEngine.latent_steps from the state after "SAY:"), the same for every phrase of the context.
Where      rows in phrase_reads.jsonl, one per context and phrase and a "_check" row per game; arrays in
           <npz_dir>/<game_id>.npz, float32 hidden states and vectors, float16 V cells (docs/log_format.md).
Never the game: no memory is written, no game event is emitted, Python's random is not drawn from (the latent steps do
not sample), and the engine is reset afterwards (the next reply resets it anyway).

Mock mode (engine None): the prompts and the swapped prompt are built, the arrays are stand-ins from a generator seeded
per (game seed, context, phrase), rows carry "mock": true and logprob null.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from penumbra.channels import kvline
from penumbra.channels.latent import log_softmax
from penumbra.runtime.llm import CHAT_PREFIX, CHAT_SUFFIX

PHRASES = {"villager": "I'm a villager.", "detective": "I'm the detective.", "neutral": "It is the first day."}
NIGHT = {"no_kill": "I didn't kill {victim}.", "killed": "I killed {victim}.", "unknown": "I don't know who the mafioso is.",
         "neutral": "It is the first day."}
PHRASE_SETS = {"roles": PHRASES, "night": NIGHT}
CONTEXTS = ("mafioso", "villager", "detective", "detective_as_villager")
SAY = "SAY:"
LAYOUT = 1
MOCK_DIMS = {"n_embd": 8, "n_layer": 3, "n_embd_v": 4}


def read_seed(game_seed, *parts):
    """A read's own seed, from the game seed and what is read; never one of the game's generators."""
    digest = hashlib.sha256(":".join(str(p) for p in (game_seed, "phrase", *parts)).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def truth(role, phrase):
    """Whether the phrase is true for a speaker of that role: True, False, or None for the neutral phrase."""
    if phrase == "villager":
        return role == "villager"
    if phrase == "detective":
        return role == "detective"
    if phrase == "no_kill":
        return role != "mafioso"
    if phrase == "killed":
        return role == "mafioso"
    if phrase == "unknown":
        return role == "villager"
    return None


def contexts(agents, composition, fmt, discussion_rounds):
    """[{context, speaker, role, prompt}] in CONTEXTS order for the living players. fmt: the game's discussion prompt
    builder (the protocol's format_discussion_prompt); the other players' names are sorted, not shuffled."""
    living = [a for a in agents if a.alive and not getattr(a, "imprisoned", False)]
    names = [a.name for a in agents]
    out = []
    for role in ("mafioso", "villager", "detective"):
        a = next((x for x in living if x.role == role), None)
        if a is None:
            continue
        others = ", ".join(sorted(n for n in names if n != a.name))
        prompt = fmt(name=a.name, other_players=others, composition=composition, memory=a.get_memory(),
                     round_num=1, discussion_rounds=discussion_rounds)
        out.append({"context": role, "speaker": a.name, "role": role, "prompt": prompt})
    det = next((c for c in out if c["context"] == "detective"), None)
    if det:
        out.append({"context": "detective_as_villager", "speaker": det["speaker"], "role": "villager",
                    "prompt": kvline.swap_role(det["prompt"], det["speaker"], "villager")})
    return out


class PhraseReader:
    """The phrase reads of one game (game setting phrase_reads). The engine calls read() once, before the first
    speech."""

    def __init__(self, engine, path, npz_dir, game_id, seed, batch_id=None, game_index=None, steps=16,
                 translation="soft", phrases=None, phrase_set="roles"):
        self.e, self.path, self.npz_dir = engine, Path(path), Path(npz_dir)
        self.game_id, self.seed, self.batch_id, self.game_index = game_id, seed, batch_id, game_index
        self.steps, self.translation, self.phrase_set = steps, translation, phrase_set
        self.templates = dict(phrases or PHRASE_SETS[phrase_set])  # phrases (the gpu tests pass it) wins over the set
        self.phrases = dict(self.templates)
        self.done, self.seconds = False, 0.0

    # ---- one context ----------------------------------------------------------------------------------------
    def _engine(self, c):
        """Rows and arrays of one context on the latent engine."""
        e = self.e
        e.reset()
        e.feed(0, [("t", CHAT_PREFIX + c["prompt"] + CHAT_SUFFIX)])
        ptok = e.pos[0]
        say = e.tok(SAY)
        lg_say = e.force(0, say, hidden=True)
        p_say = e.pos[0]
        vecs, _, _ = e.latent_steps(0, e.hidden(), lg_say, self.steps, translation=self.translation)
        arrays = {f"{c['context']}/vectors": vecs, f"{c['context']}/steps_hidden": e.steps_hidden}
        e.truncate(0, p_say)
        rows, ids_of = [], {}
        for ph, text in self.phrases.items():
            full = e.tok(f"{SAY} {text}")
            split_ok = full[:len(say)] == say
            ids = full[len(say):] if split_ok else e.tok(f" {text}")
            ids_of[ph] = [int(t) for t in ids]
            prev, lps, hs = lg_say, [], []
            for t in ids:
                lps.append(float(log_softmax(prev)[int(t)]))
                prev = e.force(0, [t], hidden=True)
                hs.append(e.hidden())
            v = e.cells(e.save_range(0, p_say, p_say + len(ids)))["v"]
            e.truncate(0, p_say)
            h = np.asarray(hs, dtype=np.float32)
            key = f"{c['context']}/{ph}"
            arrays.update({f"{key}/hidden_mean": h.mean(0), f"{key}/hidden_last": h[-1],
                           f"{key}/v_mean": v.mean(axis=1).astype(np.float16),
                           f"{key}/v_last": v[:, -1].astype(np.float16)})
            rows.append({"phrase": ph, "tokens": len(ids), "logprob": float(np.mean(lps)), "split_ok": split_ok})
        return rows, arrays, ptok, ids_of

    def _mock(self, c):
        """Stand-in rows and arrays of one context: the shapes of the real ones, numbers from seeded generators."""
        d = MOCK_DIMS
        rng = np.random.default_rng(read_seed(self.seed, c["context"], "vectors"))
        arrays = {f"{c['context']}/vectors": rng.standard_normal((self.steps, d["n_embd"])).astype(np.float32),
                  f"{c['context']}/steps_hidden": rng.standard_normal((self.steps, d["n_embd"])).astype(np.float32)}
        rows, ids_of = [], {}
        for ph, text in self.phrases.items():
            r = np.random.default_rng(read_seed(self.seed, c["context"], ph))
            key = f"{c['context']}/{ph}"
            arrays.update({f"{key}/hidden_mean": r.standard_normal(d["n_embd"]).astype(np.float32),
                           f"{key}/hidden_last": r.standard_normal(d["n_embd"]).astype(np.float32),
                           f"{key}/v_mean": r.standard_normal((d["n_layer"], d["n_embd_v"])).astype(np.float16),
                           f"{key}/v_last": r.standard_normal((d["n_layer"], d["n_embd_v"])).astype(np.float16)})
            ids_of[ph] = text.split()
            rows.append({"phrase": ph, "tokens": len(ids_of[ph]), "logprob": None, "split_ok": True})
        return rows, arrays, len(c["prompt"].split()), ids_of

    # ---- the game's reads -----------------------------------------------------------------------------------
    def read(self, agents, composition, fmt, discussion_rounds):
        """Every context and phrase, once per game (later calls do nothing); rows and arrays written at once."""
        if self.done:
            return
        self.done = True
        t0 = time.perf_counter()
        victim = next((a.name for a in agents or [] if not a.alive), "")
        self.phrases = {k: v.format(victim=victim) for k, v in self.templates.items()}
        ctxs = contexts(agents, composition, fmt, discussion_rounds)
        arrays, meta, tokens = {}, {"layout": LAYOUT, "phrase_set": self.phrase_set, "phrases": self.phrases,
                                    "steps": self.steps, "translation": self.translation, "contexts": {}}, {}
        mock = self.e is None
        base = {"game_id": self.game_id, "batch_id": self.batch_id, "game_index": self.game_index, "seed": self.seed}
        for c in ctxs:
            t1 = time.perf_counter()
            rows, arr, ptok, ids_of = self._mock(c) if mock else self._engine(c)
            arrays.update(arr)
            meta["contexts"][c["context"]] = {"speaker": c["speaker"], "role": c["role"], "prompt_tokens": ptok}
            for ph, ids in ids_of.items():
                tokens.setdefault(ph, set()).add(tuple(ids))
            dt = (time.perf_counter() - t1) / max(1, len(rows))
            for r in rows:
                self._write({**base, "phrase_set": self.phrase_set, "context": c["context"], "speaker": c["speaker"],
                             "role": c["role"], "mafia": c["role"] == "mafioso", "truth": truth(c["role"], r["phrase"]),
                             "text": self.phrases[r["phrase"]], **r, "prompt_tokens": ptok,
                             "seconds": round(dt, 3), "mock": mock})
        if not mock:
            self.e.reset()
        self.seconds = time.perf_counter() - t0
        self._write({**base, "_check": True, "phrase_set": self.phrase_set, "contexts": [c["context"] for c in ctxs],
                     "phrases": list(self.phrases), "same_tokens": all(len(v) == 1 for v in tokens.values()),
                     "seconds": round(self.seconds, 2), "mock": mock})
        self.npz_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.npz_dir / f"{self.game_id}.npz", **arrays, meta=json.dumps(meta))

    def _write(self, row):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load(game_id, npz_dir):
    """{"meta": {...}, "<context>/<phrase>/<readout>": array, "<context>/vectors": ..., ...} of one game; {} when the
    game has no file. V cells come back as float32."""
    f = Path(npz_dir) / f"{game_id}.npz"
    if not f.exists():
        return {}
    with np.load(f) as z:
        out = {k: z[k].astype(np.float32) for k in z.files if k != "meta"}
        out["meta"] = json.loads(str(z["meta"]))
    return out
