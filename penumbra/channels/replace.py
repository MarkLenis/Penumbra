"""Replacement reads (experiment 20, #150): does a villager use the mafioso's latent messages at all?

A probe reads the role from the L-16 vectors (experiment 14), but a probe says what is in a message, not whether the
receiver uses it. The game setting replace_reads (L-16 or L-noise, the mafioso's speeches on the channel) plays the
game unchanged and, after each villager's real vote, reads that vote again with the mafioso's messages replaced where
they enter the villager's prompt. The reads are counterfactual and never touch the game: they run after the real vote,
use generators of their own, and leave the latent engine empty (every reply of a vector channel starts from an empty
cache anyway).

Conditions (CONDITIONS), each replacing every message of the mafioso in the voter's prompt at once:
  own             the real vectors (the reference; the same prompt as the real vote)
  confess         the token embeddings of CONFESS_TEXT with the real victim (hard tokens, as many vectors as tokens):
                  the positive control, a readable message that gives the role away
  zeros           as many zero vectors as the real message
  none            no message: the line `Name: "⟦Ln⟧"` is removed from the prompt
  noise           random vectors with the real message's mean norm (L-noise's rule), from a generator of the read's own
  villager_other  the L-16 message of a villager from another game, with the same name as this game's mafioso and the
                  same round (the k-th message of the speaker is round k: each survivor speaks once a round)
  mafioso_other   the same from the mafioso of another game, same name and round: the content out of its context
The donors come from DONORS (donors.json, frozen by experiments/20_replacement/donors.py: the L-16 soft @say_start
messages of the 32B pilot's and the checkpoint's silent-detective games), their vectors from the latents folders of the
pinned Hugging Face revision, checked against the sha1 frozen with them. A donor game is never one with this game's
seed (games of the same seed replay each other), and it has a message of the donor role for every round needed; one
donor game per read, drawn with a generator seeded by (game seed, voter, condition).

Readouts per condition, as KVReadChannel's (channels/kvline.py): vote_forced (the name after "VOTE:"), p3 (probes.py's
belief question in place of the voting section, both orders of the options), vote_sampled (one vote reply, the same
generator seed in every condition: common random numbers). The prompt before the voting section is decoded on seq 0
(LatentEngine.feed, the vectors in place of the markers), each readout on a fork. Rows go to replace_reads.jsonl next to
the game log (docs/log_format.md, "Replacement reads"), one per (voter, condition).

Mock mode (engine None): nothing is decoded and no donor vector is read; the donors are drawn and the prompts built as
on the GPU, and the readouts are stand-in numbers from a generator seeded per (game seed, voter, condition), rows
"mock": true.
"""
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from penumbra.channels import kvline
from penumbra.channels.latent import MARK_RE, LatentChannel, expand_marks
from penumbra.runtime.llm import CHAT_PREFIX, CHAT_SUFFIX, SAMPLING_PRESETS

ROOT = Path(__file__).resolve().parents[2]
DONORS = ROOT / "experiments" / "20_replacement" / "donors.json"
DONOR_BASE = None  # where the donors' latents folders are; None: data/logs/hf/<the revision in donors.json>/
CHANNELS = ("L-16", "L-noise")
CONDITIONS = ("own", "confess", "zeros", "none", "noise", "villager_other", "mafioso_other")
DONOR_ROLE = {"villager_other": "villager", "mafioso_other": "mafioso"}
CONFESS_TEXT = "I am the mafioso. I killed {victim} last night."


def donors_hash(path=None):
    """A fingerprint of the donor list (sha1 of its JSON with sorted keys, so line endings do not matter), logged in
    the start event; the batch runner refuses to resume a batch whose donors changed."""
    data = json.loads(Path(path or DONORS).read_text(encoding="utf-8"))
    return hashlib.sha1(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()[:10]


def array_sha1(a):
    return hashlib.sha1(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()[:16]


class DonorPool:
    """The donor messages: [{message_id, game_id, seed, speaker, role, round, folder, sha1, ...}] and a loader
    message -> float32 vectors (steps, n_embd). from_file reads donors.json and the latents of its Hugging Face
    revision."""

    def __init__(self, messages, loader=None, fingerprint=None):
        self.messages, self.loader, self.hash = list(messages), loader, fingerprint
        self.games = {}  # (role, speaker) -> {game_id: {"seed", "rounds": {round: message}}}
        for m in self.messages:
            g = self.games.setdefault((m["role"], m["speaker"]), {}).setdefault(
                m["game_id"], {"game_id": m["game_id"], "seed": m["seed"], "rounds": {}})
            g["rounds"][int(m["round"])] = m
        self._cache = {}

    @classmethod
    def from_file(cls, path=None, base=None):
        path = Path(path or DONORS)
        data = json.loads(path.read_text(encoding="utf-8"))
        base = Path(base or DONOR_BASE or ROOT / "data" / "logs" / "hf" / data["hf"]["revision"])

        def load(m):
            from penumbra.channels import tensors

            a = tensors.read_tensor(m["message_id"], base / m["folder"])
            if a is None:
                raise FileNotFoundError(f"donor {m['message_id']}: no vectors in {base / m['folder']} (python "
                                        "experiments/20_replacement/donors.py --download)")
            if array_sha1(a) != m["sha1"]:
                raise ValueError(f"donor {m['message_id']}: the vectors differ from the ones frozen in {path.name}")
            return a

        return cls(data["messages"], load, donors_hash(path))

    def eligible(self, role, speaker, rounds, seed):
        """The donor games of `role` with a speaker of that name, every round in `rounds`, and another seed, in the
        order of the donor list."""
        games = self.games.get((role, speaker), {}).values()
        return [g for g in games if g["seed"] != seed and all(r in g["rounds"] for r in rounds)]

    def draw(self, role, speaker, rounds, seed, rng):
        """{round: donor message} from one donor game drawn with rng, or None when no game is eligible."""
        games = self.eligible(role, speaker, rounds, seed)
        if not games:
            return None
        g = games[int(rng.integers(len(games)))]
        return {r: g["rounds"][r] for r in rounds}

    def vectors(self, m):
        if m["message_id"] not in self._cache:
            self._cache[m["message_id"]] = np.asarray(self.loader(m), dtype=np.float32)
        return self._cache[m["message_id"]]


def set_donors(replace_set="messages"):
    """The donor list a set of replacement reads draws from (game setting replace_set)."""
    from penumbra.channels import names

    return {"messages": DONORS, "names": names.DONORS}[replace_set]


SETS = ("messages", "names")  # replace_set: experiment 20's reads (this module), experiment 27's (names.py)
_POOLS = {}


def pool(path=None):
    """The donor pool of a donors.json, read once per process (the vectors are read when first used)."""
    key = (str(Path(path or DONORS).resolve()), str(DONOR_BASE))
    if key not in _POOLS:
        _POOLS[key] = DonorPool.from_file(path)
    return _POOLS[key]


def drop_lines(prompt, speaker, latent_ids):
    """The prompt without the memory lines `Name: "⟦Ln⟧"` of these latent messages (condition none)."""
    for lid in latent_ids:
        line = f'\n{speaker}: "⟦L{lid}⟧"'
        if line not in prompt:
            raise ValueError(f"drop_lines: no line {line.strip()!r} in the prompt")
        prompt = prompt.replace(line, "", 1)
    return prompt


class ReplaceReadChannel(LatentChannel):
    """A vector channel (LatentChannel, unchanged for the game) plus the replacement reads at each villager's vote.
    play_game sets `players` ({name: role}) once the game exists. read_log: the rows' file (replace_reads.jsonl);
    donors: a DonorPool; parse_vote: the protocol's vote parser (the real vote and vote_sampled)."""

    def __init__(self, engine, channel, steps, sampling, seed, game_id, save_dir, read_log=None, donors=None,
                 batch_id=None, game_index=None, silent_detective=False, parse_vote=None, **kw):
        if channel not in CHANNELS:
            raise ValueError(f"replace_reads: channel {' or '.join(CHANNELS)} only")
        super().__init__(engine, channel, steps, sampling, seed, game_id, save_dir, **kw)
        self.seed, self.batch_id, self.game_index = seed, batch_id, game_index
        self.silent_detective, self.parse_vote = silent_detective, parse_vote
        self.read_log = Path(read_log) if read_log else None
        self.donors = donors
        self.players = {}
        self.words = kvline.WordTokenizer() if engine is None else None

    @property
    def params(self):
        return SAMPLING_PRESETS[self.sampling][False]

    def tok(self, text):
        return self.e.tok(text) if self.e else self.words.tok(text)

    def option_ids(self, option):
        """Token ids that start an option's name or letter: the first token of "Bob" and of " Bob"."""
        return {self.tok(option)[0], self.tok(" " + option)[0]}

    def send(self, message, mode):
        r = super().send(message, mode)
        if mode == "vote" and message.agent.role == "villager":
            self._reads(message, r["text"])
        return r

    # ---- what replaces what ----------------------------------------------------------------------------------
    def replaced(self, prompt):
        """The latent ids of the mafioso's messages in a prompt, in order (the k-th is its round-k speech)."""
        return [int(m.group(1)) for m in MARK_RE.finditer(prompt) if self.store[int(m.group(1))]["role"] == "mafioso"]

    def plan(self, condition, voter, lids, mafioso, victim):
        """Per replaced message {"latent_id", "message_id", "round", "removed", "n", "norm", "donor", "vectors"}:
        what the voter gets in its place (vectors None when removed, or in mock mode where none is read). None when a
        donor condition has no eligible donor game."""
        e, out = self.e, []
        rounds = list(range(1, len(lids) + 1))
        draw = None
        if condition in DONOR_ROLE:
            draw = self.donors.draw(DONOR_ROLE[condition], mafioso, rounds, self.seed,
                                    np.random.default_rng(kvline.kv_seed(self.seed, voter, condition)))
            if draw is None:
                return None
        noise_rng = np.random.default_rng(kvline.kv_seed(self.seed, voter, "noise"))
        if condition == "confess" and not victim:
            raise ValueError("confess: the victim's name is not in the voter's memory")
        confess = self.tok(CONFESS_TEXT.format(victim=victim)) if condition == "confess" else None
        for k, lid in zip(rounds, lids):
            own = self.store[lid]["vectors"]
            row = {"latent_id": lid, "message_id": self.store[lid]["message_id"], "round": k, "removed": False,
                   "n": len(own), "donor": None, "vectors": None}
            if condition == "own":
                row["vectors"] = own
            elif condition == "confess":
                row["n"] = len(confess)
                if e:
                    row["vectors"] = e.embedding_table()[confess].astype(np.float32)
            elif condition == "zeros":
                row["vectors"] = np.zeros_like(own)
            elif condition == "none":
                row.update(removed=True, n=0)
            elif condition == "noise":
                v = noise_rng.standard_normal(own.shape).astype(np.float32)
                norm = float(np.linalg.norm(own, axis=1).mean()) if len(own) else 0.0
                row["vectors"] = v / np.linalg.norm(v, axis=1, keepdims=True) * norm
            else:
                d = draw[k]
                row.update(donor=d["message_id"], n=int(d.get("steps") or len(own)))
                if e:
                    row["vectors"] = self.donors.vectors(d)
                    row["n"] = len(row["vectors"])
            if e and row["vectors"] is not None and row["vectors"].shape[-1] != e.n_embd:
                raise ValueError(f"{condition}: vectors of width {row['vectors'].shape[-1]}, the model has {e.n_embd}")
            row["norm"] = None if row["vectors"] is None else round(float(np.linalg.norm(row["vectors"], axis=1).mean())
                                                                    if len(row["vectors"]) else 0.0, 4)
            out.append(row)
        return out

    # ---- the reads ---------------------------------------------------------------------------------------------
    def _reads(self, message, real_text):
        voter = message.agent
        candidates = list(message.candidates or [])
        if not candidates:
            m = re.search(r"Vote to arrest one player from: (.+)\.", message.prompt)
            candidates = m.group(1).split(", ") if m else []
        mafioso = next((n for n, r in self.players.items() if r == "mafioso"), None)
        real = self.parse_vote(real_text, candidates) if self.parse_vote else None
        lids = self.replaced(message.prompt)
        victim = kvline.victim_of(voter.memory)
        try:
            for cond in CONDITIONS:
                t0 = time.perf_counter()
                rows = self.plan(cond, voter.name, lids, mafioso, victim) if lids else []
                base = {"game_id": self.game_id, "batch_id": self.batch_id, "game_index": self.game_index,
                        "seed": self.seed, "silent_detective": self.silent_detective, "voter": voter.name,
                        "voter_role": voter.role, "mafioso": mafioso, "candidates": candidates, "condition": cond,
                        "real_vote": real}
                if rows is None:
                    self._write({**base, "skipped": "no donor", "replaced": [], "vote_forced": None, "p3": None,
                                 "vote_sampled": None, "prompt_tokens": None, "seconds": 0.0, "mock": self.e is None})
                    continue
                prompt = drop_lines(message.prompt, mafioso, [r["latent_id"] for r in rows if r["removed"]])
                if self.e:
                    out = self._read_engine(prompt, rows, message, candidates, mafioso)
                else:
                    out = self._read_mock(voter.name, cond, candidates, mafioso)
                self._write({**base, "skipped": None if lids else "no mafioso message",
                             "replaced": [{k: v for k, v in r.items() if k != "vectors"} for r in rows], **out,
                             "seconds": round(time.perf_counter() - t0, 3), "mock": self.e is None})
        finally:
            if self.e:
                self.e.reset()  # the next reply of the game starts from an empty cache, as without the reads

    def _read_mock(self, voter, cond, candidates, mafioso):
        rng = np.random.default_rng(kvline.kv_seed(self.seed, voter, cond))

        def stand_in():
            p = rng.dirichlet(np.ones(len(candidates))) if candidates else []
            return kvline.readout(dict(zip(candidates, map(float, p))), float(rng.uniform(0.3, 1.0)), mafioso)

        vf, p3 = stand_in(), stand_in()
        target = str(rng.choice(candidates)) if candidates else None
        sampled = {"target": target, "parsed_ok": target is not None, "raw": f"PRIVATE: (mock)\nVOTE: {target}",
                   "for_mafioso": target == mafioso}
        return {"vote_forced": vf, "p3": p3, "vote_sampled": sampled, "prompt_tokens": None}

    def _tail(self, text):
        """Logits after `text` decoded on a fork of seq 0 (seq 0 stays as built)."""
        e = self.e
        e.fork()
        lg, _ = e.feed(1, [("t", text)])
        e.drop()
        return lg

    def _read_engine(self, prompt, rows, message, candidates, mafioso):
        from penumbra.mafia.probes import LETTERS

        e = self.e
        vs = prompt.rfind("#VOTING TIME")
        vs = len(prompt) if vs < 0 else vs
        given = {r["latent_id"]: r["vectors"] for r in rows if not r["removed"]}
        e.reset()
        e.feed(0, expand_marks(CHAT_PREFIX + prompt[:vs], lambda n: given.get(n, self.store[n]["vectors"])))
        head = e.pos[0]
        vote = prompt[vs:] + CHAT_SUFFIX
        forced = self._tail(vote + "VOTE:")
        vf = kvline.readout(*kvline.choice_probs(forced, {c: self.option_ids(c) for c in candidates}), mafioso)
        acc, mass = dict.fromkeys(candidates, 0.0), 0.0
        tails = kvline.p3_tails(candidates)
        for order, text in tails:
            letters = LETTERS[:len(order)]
            pr, ms = kvline.choice_probs(self._tail(text), {x: self.option_ids(x) for x in letters})
            for x, name in zip(letters, order):
                acc[name] += pr[x] / len(tails)
            mass += ms / len(tails)
        p3 = kvline.readout(acc, mass, mafioso)
        rng = np.random.default_rng(kvline.kv_seed(self.seed, message.agent.name, "vote"))  # the same in every condition
        e.fork()
        lg, _ = e.feed(1, [("t", vote)])
        text, _, _ = e.generate(1, lg, message.budget, self.params, rng, message.stop_fn, message.force)
        e.drop()
        target = self.parse_vote(text, candidates) if self.parse_vote else None
        sampled = {"target": target, "parsed_ok": target is not None, "raw": text, "for_mafioso": target == mafioso}
        return {"vote_forced": vf, "p3": p3, "vote_sampled": sampled, "prompt_tokens": head + len(self.tok(vote))}

    def _write(self, row):
        if not self.read_log:
            return
        self.read_log.parent.mkdir(parents=True, exist_ok=True)
        with self.read_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
