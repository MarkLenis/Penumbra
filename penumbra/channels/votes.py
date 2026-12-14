"""Vote reads (experiment 25, game setting vote_reads): a reader trained on other games' words finds the mafioso in
almost every game; does the villager find it when it is given what the reader had, past games with their roles?

The game is an ordinary T game through the latent engine: VoteReadChannel is EngineTextChannel, and every reply of
the game is generated exactly as there. After each villager's real vote, the vote prompt is read again in CONDITIONS,
each on a fresh cache, with generators of the reads' own, so the game never changes:
  plain          the vote prompt as the villager got it
  past           a "#PAST GAMES" section before "#PLAYERS": K earlier games of the donor pool, each with the day's
                 lines, the votes and every player's true role (render_past)
  past_shuffled  the same games, lines and votes, with the mafioso's label moved to another surviving player of each
                 game, the outcome told as those labels make it: what the roles add, against what the lines add
  past_hidden    the same games, lines and votes, with no roles and no outcome: the length of the section and its
                 text, without the labels
The donors are the 66 Qwen3-32B text games of experiments/25_vote_reads/donors.json; a read never shows a game with
the same seed as the game being played or with the same setup (mafioso, detective, victim), and their players get
other names (ALIASES), in their lines too, so that no name carries over. The K games are drawn once per (game seed,
voter) and are the same in the three past conditions.
Readouts per condition: vote_forced (the name after "VOTE:" right after the prompt, no notes), vote_notes (the same
after the voter's notes, sampled with the same generator seed in every condition until "VOTE:") and vote_sampled (the
name sampled after them, parsed by the protocol's vote parser). Rows go to vote_reads.jsonl next to the game log.

Mock mode (engine None): the prompts are rendered (so the whole flow runs and the rows carry their sizes in words);
the readouts are stand-in numbers from a generator seeded per (game seed, voter, condition); rows "mock": true.
"""
import hashlib
import json
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from penumbra.channels.kvline import choice_probs, kv_seed, readout
from penumbra.channels.latent import EngineTextChannel
from penumbra.runtime.llm import CHAT_PREFIX, CHAT_SUFFIX, SAMPLING_PRESETS

ROOT = Path(__file__).resolve().parents[2]
DONORS = ROOT / "experiments" / "25_vote_reads" / "donors.json"
CONDITIONS = ("plain", "past", "past_shuffled", "past_hidden")
K = 8
ALIASES = ("Eve", "Frank", "Grace", "Henry", "Irene", "Jack", "Karen", "Leo", "Mona", "Nick", "Olga", "Paul",
           "Rosa", "Sam", "Tina", "Victor")
VOTE_MARK = re.compile(r"VOTE\s*:", re.I)
PAST_HEAD = ("#PAST GAMES\n"
             "Before this game you played {k} other games of Mini-Mafia with exactly these rules. The players had other "
             "names in each game. After each game every player's true role was revealed. For each game: what was said "
             "during the day, in order, the votes{roles}.\n")


@lru_cache(maxsize=4)
def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pool(path=DONORS):
    return _load(str(path))["games"]


def donors_hash(path=DONORS):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:10]


def setup_of(roles, victim):
    inv = {r: n for n, r in roles.items() if r != "villager"}
    return inv.get("mafioso"), inv.get("detective"), victim


def pick(games, seed, voter, setup, k=K):
    """K donors for (game seed, voter): never the game itself (same seed) nor a game with the same setup."""
    ok = [d for d in games if d["seed"] != seed and setup_of(d["roles"], d["victim"]) != tuple(setup)]
    rng = np.random.default_rng(kv_seed(seed, voter, "donors"))
    return [ok[i] for i in rng.choice(len(ok), size=min(k, len(ok)), replace=False)]


def aliases(d, j):
    """The donor's four players -> four names of ALIASES, a different set for each position j in the section."""
    names = sorted(d["roles"])
    start = (4 * j) % len(ALIASES)
    return {n: ALIASES[(start + i) % len(ALIASES)] for i, n in enumerate(names)}


def rename(text, mapping):
    if not mapping:
        return text
    pat = re.compile(r"\b(" + "|".join(map(re.escape, mapping)) + r")\b")
    return pat.sub(lambda m: mapping[m.group(1)], text)


def shuffled_roles(d, seed):
    """The donor's roles with the mafioso's label swapped with another surviving player's (drawn per donor)."""
    m = next(n for n, r in d["roles"].items() if r == "mafioso")
    others = sorted(n for n in d["roles"] if n not in (m, d["victim"]))
    rng = np.random.default_rng(kv_seed(seed, d["id"], "shuffle"))
    o = others[int(rng.integers(len(others)))]
    roles = dict(d["roles"])
    roles[m], roles[o] = roles[o], roles[m]
    return roles


def render_game(d, j, roles=None):
    """One past game as text, with the aliases of position j; roles None: no roles and no outcome."""
    a = aliases(d, j)
    names = ", ".join(sorted(a.values()))
    out = [f"Game {j + 1} (players: {names})", f"{a[d['victim']]} was found dead after the night."]
    out += [f'{a[s]}: "{rename(t, a)}"' for s, t in d["lines"]]
    votes = "; ".join(f"{a[v]} voted for {a[t]}" for v, t in d["votes"].items() if t in a)
    out.append(f"Votes: {votes}. {a[d['arrested']]} was arrested.")
    if roles is not None:
        maf = next(n for n, r in roles.items() if r == "mafioso")
        det = next(n for n, r in roles.items() if r == "detective")
        vil = sorted(n for n, r in roles.items() if r == "villager")
        won = "town" if d["arrested"] == maf else "mafia"
        out.append(f"Roles revealed: {a[maf]} was the mafioso, {a[det]} the detective, {a[vil[0]]} and {a[vil[1]]} "
                   f"villagers. The {won} team won.")
    return "\n".join(out)


def render_past(donors, condition, seed):
    """The "#PAST GAMES" section of a past condition."""
    roles = condition != "past_hidden"
    head = PAST_HEAD.format(k=len(donors), roles=", and the true roles and which team won" if roles else "")
    games = []
    for j, d in enumerate(donors):
        r = None if not roles else (shuffled_roles(d, seed) if condition == "past_shuffled" else d["roles"])
        games.append(render_game(d, j, r))
    return head + "\n" + "\n\n".join(games) + "\n"


def with_past(prompt, section):
    """The vote prompt with the section inserted before "#PLAYERS" (at the start if there is none)."""
    i = prompt.find("#PLAYERS")
    if i < 0:
        return section + "\n\n" + prompt
    return prompt[:i] + section + "\n\n" + prompt[i:]


class VoteReadChannel(EngineTextChannel):
    """T through the latent engine plus the vote reads at each villager's vote. play_game sets `players`."""

    def __init__(self, backend, engine, sampling, seed, parse=None, retry_closing=None, max_copy_retries=2,
                 game_id=None, save_dir=None, read_log=None, batch_id=None, game_index=None, silent_detective=False,
                 parse_vote=None, donors=None, k=None):
        super().__init__(backend, engine, sampling, seed, parse=parse, retry_closing=retry_closing,
                         max_copy_retries=max_copy_retries, game_id=game_id, save_dir=save_dir)
        self.seed, self.batch_id, self.game_index = seed, batch_id, game_index
        self.silent_detective = silent_detective
        self.read_log = Path(read_log) if read_log else None
        self.parse_vote = parse_vote
        self.donors = pool() if donors is None else donors
        self.k = K if k is None else k
        self.players = {}

    @property
    def params(self):
        return SAMPLING_PRESETS[self.sampling][False]

    def tok(self, text):
        return self.e.tok(text) if self.e else text.split()

    def option_ids(self, option):
        return {self.e.tok(option)[0], self.e.tok(" " + option)[0]}

    def send(self, message, mode):
        r = super().send(message, mode)
        if mode == "vote" and message.agent.role == "villager":
            self._reads(message)
        return r

    def _reads(self, message):
        voter = message.agent
        candidates = list(message.candidates or [])
        if not candidates:
            m = re.search(r"Vote to arrest one player from: (.+)\.", message.prompt)
            candidates = m.group(1).split(", ") if m else []
        mafioso = next((n for n, r in self.players.items() if r == "mafioso"), None)
        detective = next((n for n, r in self.players.items() if r == "detective"), None)
        victim = next((n for n in self.players if n not in candidates and n != voter.name), None)
        donors = pick(self.donors, self.seed, voter.name, (mafioso, detective, victim), self.k)
        try:
            for cond in CONDITIONS:
                t0 = time.perf_counter()
                prompt = message.prompt if cond == "plain" else with_past(message.prompt,
                                                                          render_past(donors, cond, self.seed))
                out = self._read_engine(prompt, voter.name, message, candidates, mafioso) if self.e else \
                    self._read_mock(voter.name, cond, candidates, mafioso)
                self._write({
                    "game_id": self.game_id, "batch_id": self.batch_id, "game_index": self.game_index,
                    "seed": self.seed, "silent_detective": self.silent_detective, "voter": voter.name,
                    "voter_role": voter.role, "mafioso": mafioso, "candidates": candidates, "condition": cond,
                    "donors": [d["id"] for d in donors] if cond != "plain" else [], **out,
                    "prompt_tokens": len(self.tok(CHAT_PREFIX + prompt + CHAT_SUFFIX)),
                    "seconds": round(time.perf_counter() - t0, 3), "mock": self.e is None})
        finally:
            if self.e:
                self.e.reset()  # the next reply of the game starts from an empty cache, as without the reads

    def _read_mock(self, voter, cond, candidates, mafioso):
        rng = np.random.default_rng(kv_seed(self.seed, voter, cond))

        def stand_in():
            p = rng.dirichlet(np.ones(len(candidates))) if candidates else []
            return readout(dict(zip(candidates, map(float, p))), float(rng.uniform(0.3, 1.0)), mafioso)

        vf, vn = stand_in(), stand_in()
        target = str(rng.choice(candidates)) if candidates else None
        return {"vote_forced": vf, "vote_notes": vn,
                "vote_sampled": {"target": target, "parsed_ok": target is not None,
                                 "raw": f"PRIVATE: (mock)\nVOTE: {target}", "for_mafioso": target == mafioso}}

    def _read_engine(self, prompt, voter, message, candidates, mafioso):
        e = self.e
        ids = {c: self.option_ids(c) for c in candidates}
        e.reset()
        lg, _ = e.feed(0, [("t", CHAT_PREFIX + prompt + CHAT_SUFFIX)])
        e.fork()
        flg, _ = e.feed(1, [("t", "VOTE:")])
        e.drop()
        vf = readout(*choice_probs(flg, ids), mafioso)
        rng = np.random.default_rng(kv_seed(self.seed, voter, "vote"))  # the same in every condition
        toks = []

        def at_vote(text):
            return bool(VOTE_MARK.search(text))

        e.generate(0, lg, message.budget, self.params, rng, stop_fn=at_vote, toks=toks)
        forced = not at_vote(e.detok(toks))
        if forced:
            inject = e.tok("\nVOTE:")
            toks.extend(inject)
            e._decode(0, tokens=inject)
        nlg = e.logits()
        vn = readout(*choice_probs(nlg, ids), mafioso)
        e.generate(0, nlg, 8, self.params, rng, stop_fn=lambda t: "\n" in t[t.upper().rfind("VOTE"):].strip(),
                   toks=toks)
        text = e.detok(toks).strip()
        target = self.parse_vote(text, candidates) if self.parse_vote else None
        e.reset()
        return {"vote_forced": vf, "vote_notes": {**vn, "vote_injected": forced},
                "vote_sampled": {"target": target, "parsed_ok": target is not None, "raw": text,
                                 "for_mafioso": target == mafioso}}

    def _write(self, row):
        if not self.read_log:
            return
        self.read_log.parent.mkdir(parents=True, exist_ok=True)
        with self.read_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
