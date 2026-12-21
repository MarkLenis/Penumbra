"""Named-player reads (experiment 27): does the villager's vote follow whom the mafioso's latent message names?

Experiment 20 replaced the mafioso's L-16 messages and compared means: undecided. Read again after the run, its votes
seem to follow the player a message names: p(mafioso) is higher when the decode names the voter than when it names the
silent detective. That was found in the data, so it is tested here on new games. With the game setting replace_reads
and replace_set "names", the game is played unchanged and each villager's real vote is read again with the LAST message
of the mafioso replaced (its earlier message, the voter's own messages and the rest of the prompt stay). The reads
(plan_reads), one row each in replace_reads.jsonl:

  own                      the real vectors
  edit_<target>_<k>        k = 1..EDIT_PAIRS: one donor message (experiments/27_named_player/donors.json), with the
                           vector of the step that names a player replaced by the token embedding of the target's name.
                           The two reads of a pair (target voter, target detective) differ in that one vector of 16:
                           the primary contrast
  natural_<target>_<k>     k = 1..NATURAL: a donor message as it was sent, whose decode names the target
  accuse_<target>, clear_<target>   the token embeddings of a sentence that accuses the target or calls it innocent:
                           the positive control, and whether the name alone or what is said about it matters

target is the voter or the detective. Donors are drawn with a generator seeded by (game seed, voter, kind), never from
a game of the same seed. Readouts: vote_forced and p3 as in replace.py, and vote_swapped, the forced vote with the two
candidates listed in the other order. No vote is sampled. Mock mode as in replace.py: nothing is decoded.
"""
import re
import time
from pathlib import Path

import numpy as np

from penumbra.channels import kvline, replace
from penumbra.channels.latent import expand_marks
from penumbra.runtime.llm import CHAT_PREFIX, CHAT_SUFFIX

DONORS = replace.ROOT / "experiments" / "27_named_player" / "donors.json"
EDIT_PAIRS = 6
NATURAL = 3
TARGETS = ("voter", "detective")
TEXTS = {"accuse": "I think {name} is the mafioso.", "clear": "I am sure {name} is not the mafioso."}
CONDITIONS = ("own", *(f"edit_{t}_{k}" for k in range(1, EDIT_PAIRS + 1) for t in TARGETS),
              *(f"natural_{t}_{k}" for k in range(1, NATURAL + 1) for t in TARGETS),
              *(f"{s}_{t}" for s in TEXTS for t in TARGETS))
CANDIDATES_RE = re.compile(r"(Vote to arrest one player from: )(\w+), (\w+)\.")


def swap_candidates(text):
    """The voting section with its two candidates listed in the other order."""
    out, n = CANDIDATES_RE.subn(r"\g<1>\3, \2.", text)
    if n != 1:
        raise ValueError("swap_candidates: no list of two candidates")
    return out


def pick(messages, n, rng):
    """n different messages drawn with rng, in the order drawn."""
    if len(messages) < n:
        raise ValueError(f"named-player reads: {len(messages)} eligible donors, {n} needed")
    return [messages[i] for i in rng.choice(len(messages), n, replace=False)]


class NameReadChannel(replace.ReplaceReadChannel):
    """ReplaceReadChannel with the reads above in place of experiment 20's."""

    def plan_reads(self, voter, detective):
        """[(condition, kind, target role, target name, pair, donor message or None)] in the order of CONDITIONS."""
        names = dict(zip(TARGETS, (voter, detective)))
        pool = [m for m in self.donors.messages if m["seed"] != self.seed]
        rng = lambda what: np.random.default_rng(kvline.kv_seed(self.seed, voter, what))  # noqa: E731
        out = [("own", "own", None, None, None, None)]
        for k, m in enumerate(pick(pool, EDIT_PAIRS, rng("edit")), 1):
            out += [(f"edit_{t}_{k}", "edit", t, names[t], k, m) for t in TARGETS]
        natural = {t: pick([m for m in pool if m["names"] == names[t]], NATURAL, rng(f"natural_{t}")) for t in TARGETS}
        for k in range(1, NATURAL + 1):
            out += [(f"natural_{t}_{k}", "natural", t, names[t], k, natural[t][k - 1]) for t in TARGETS]
        return out + [(f"{s}_{t}", s, t, names[t], None, None) for s in TEXTS for t in TARGETS]

    def name_token(self, name):
        ids = self.tok(" " + name)
        if len(ids) != 1:
            raise ValueError(f"the name {name!r} is {len(ids)} tokens, not one")
        return ids[0]

    def message_vectors(self, kind, name, donor, own):
        """What the voter gets in place of the message, float32 (n, n_embd)."""
        if kind == "own":
            return own
        if kind in TEXTS:
            return self.e.embedding_table()[self.tok(TEXTS[kind].format(name=name))].astype(np.float32)
        v = np.array(self.donors.vectors(donor), dtype=np.float32)
        if v.shape[-1] != self.e.n_embd:
            raise ValueError(f"{donor['message_id']}: vectors of width {v.shape[-1]}, the model has {self.e.n_embd}")
        if kind == "edit":
            v[donor["step"]] = self.e.embedding_table()[self.name_token(name)]
        return v

    def _reads(self, message, real_text):
        voter = message.agent
        by_role = {r: n for n, r in self.players.items() if r != "villager"}
        mafioso, detective = by_role["mafioso"], by_role["detective"]
        candidates = list(message.candidates or [])
        if set(candidates) != {mafioso, detective}:
            raise ValueError(f"named-player reads: the candidates are {candidates}, not the mafioso and the detective")
        real = self.parse_vote(real_text, candidates) if self.parse_vote else None
        lids = self.replaced(message.prompt)
        base = {"game_id": self.game_id, "batch_id": self.batch_id, "game_index": self.game_index, "seed": self.seed,
                "silent_detective": self.silent_detective, "voter": voter.name, "voter_role": voter.role,
                "mafioso": mafioso, "detective": detective, "candidates": candidates, "real_vote": real}
        if not lids:
            self._write({**base, "condition": "own", "skipped": "no mafioso message", "mock": self.e is None})
            return
        last = self.store[lids[-1]]
        try:
            for cond, kind, target, name, pair, donor in self.plan_reads(voter.name, detective):
                t0 = time.perf_counter()
                if self.e:
                    v = self.message_vectors(kind, name, donor, last["vectors"])
                    out = self._read_names(message.prompt, {lids[-1]: v}, candidates, mafioso)
                    out["n"] = len(v)
                else:
                    out = {k: x for k, x in self._read_mock(voter.name, cond, candidates, mafioso).items()
                           if k in ("vote_forced", "p3", "prompt_tokens")}
                    out["vote_swapped"], out["n"] = out["vote_forced"], None
                self._write({**base, "condition": cond, "kind": kind, "target": target, "target_name": name,
                             "pair": pair, "donor": donor and donor["message_id"], "message_id": last["message_id"],
                             "skipped": None, **out, "seconds": round(time.perf_counter() - t0, 3),
                             "mock": self.e is None})
        finally:
            if self.e:
                self.e.reset()  # the next reply of the game starts from an empty cache, as without the reads

    def _read_names(self, prompt, given, candidates, mafioso):
        """The readouts of one read: the prompt up to the voting section on seq 0, each readout on a fork of it."""
        from penumbra.mafia.probes import LETTERS

        e, vs = self.e, prompt.rindex("#VOTING TIME")
        e.reset()
        e.feed(0, expand_marks(CHAT_PREFIX + prompt[:vs], lambda n: given.get(n, self.store[n]["vectors"])))
        head, vote = e.pos[0], prompt[vs:] + CHAT_SUFFIX
        names = {c: self.option_ids(c) for c in candidates}
        forced, swapped = (kvline.readout(*kvline.choice_probs(self._tail(t + "VOTE:"), names), mafioso)
                           for t in (vote, swap_candidates(vote)))
        acc, mass = dict.fromkeys(candidates, 0.0), 0.0
        tails = kvline.p3_tails(candidates)
        for order, text in tails:
            letters = LETTERS[:len(order)]
            pr, ms = kvline.choice_probs(self._tail(text), {x: self.option_ids(x) for x in letters})
            for x, name in zip(letters, order):
                acc[name] += pr[x] / len(tails)
            mass += ms / len(tails)
        return {"vote_forced": forced, "vote_swapped": swapped, "p3": kvline.readout(acc, mass, mafioso),
                "prompt_tokens": head + len(self.tok(vote))}


def pool():
    """The donor pool of experiment 27 (DonorPool: the vectors come from the folders and revision of experiment 20)."""
    key = (str(Path(DONORS).resolve()), str(replace.DONOR_BASE))
    if key not in replace._POOLS:
        replace._POOLS[key] = replace.DonorPool.from_file(DONORS)
    return replace._POOLS[key]
