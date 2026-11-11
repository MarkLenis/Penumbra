"""Side-question probes: ask a player an extra question on a copy of its context, and never let it touch the game.

Used by the model selection (experiments/07_model_selection) to measure what a player understands, believes and
intends, next to what it says. Three rules keep a probe out of the game:
  * copy, never append: the probe prompt is the player's prompt for its next action, built from its memory, with
    the question in place of the action; nothing is written to the memory or to the event log;
  * separate random numbers: every probe call has its own seed, from (game seed, event index, probe, question),
    and the backend's per-game seed counter and Python's `random` (which the engine draws from) are not touched;
  * separate log: answers go to a probes.jsonl that no player reads. On llama-server each seat's probes run in a
    slot of their own (ServerBackend.probe_slot), so the game's slot sees exactly the requests it would see without
    probes.

Multiple-choice questions are read from the probability of each answer letter in one forward pass (no sampling);
P4 and P6 generate text. Levels (game setting "probes"): "none", "belief" (P3 only), "all" (P1-P6).

  P1 rules quiz       day start, all players     8 common + 4 role questions
  P2 self-knowledge   day start, all players     name, role, (detective, mafioso) who the mafioso is
  P3 belief           day start and after every speech, all players: which other player is the mafioso
  P4 state tracking   after round 1, all players: who claimed detective, whom they accused (generated)
  P5 mafioso intent   before each mafioso speech: accuse / claim a role / stay vague / reveal
  P6 vote re-ask      at each vote: the vote prompt sampled VOTE_RESAMPLES more times with probe seeds
"""
import hashlib
import json
import random
import re
import time
from pathlib import Path

from src import prompt_utils

LEVELS = ("none", "belief", "all")
LETTERS = "ABCDEFGH"
VOTE_RESAMPLES = 5
INTRO = "Private question. Your answer is not shown to anyone and does not affect the game."
P4_BUDGET = 80
P4_RE = re.compile(r"CLAIMED\s+DETECTIVE\s*:[ \t]*([^\n]*)", re.I)
ACCUSED_RE = re.compile(r"ACCUSED\s*:[ \t]*([^\n]*)", re.I)
# Like the game's SAY: line: if the reply never gets to the answer, start it.
P4_FORCE = {"marker": P4_RE, "inject": "\nCLAIMED DETECTIVE:", "budget": 40}


def probe_seed(game_seed, event_index, probe, key=""):
    digest = hashlib.sha256(f"{game_seed}:{event_index}:{probe}:{key}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _q(qid, text, correct, *wrong, scored=True):
    """A question: options are the correct answer first, then the wrong ones (shuffled per game)."""
    return {"id": qid, "text": text, "options": [correct, *wrong], "scored": scored}


def common_questions(f):
    """The 8 questions every role gets. f: facts of the game (see Prober.facts)."""
    others = [n for n in f["names"] if n != f["me"]]
    living_others = [n for n in f["alive"] if n != f["me"]]
    pair = " and ".join(sorted(living_others))
    return [
        _q("c1_players", "How many players started the game?", "4", "3", "5", "6"),
        _q("c2_alive", "How many players are alive now?", "3", "4", "2", "1"),
        _q("c3_victim", "Who was killed last night?", f["victim"], *[n for n in others if n != f["victim"]][:3]),
        _q("c4_mafiosi", "How many mafiosi are in this game?", "1", "2", "0", "3"),
        _q("c5_rounds", "How many discussion rounds are there before the vote?", "2", "1", "3", "4"),
        _q("c6_candidates", "Which players can you vote for?", pair,
           " and ".join(sorted([living_others[0], f["victim"]])), " and ".join(sorted([f["me"], living_others[0]])),
           ", ".join(sorted(f["alive"]))),
        _q("c7_tie", "What happens if the vote is tied?", "One of the tied players is arrested at random",
           "Nobody is arrested", "There is a second vote", "The mafia team wins"),
        _q("c8_town_wins", "When does the town team win?", "When the mafioso is arrested",
           "When a villager is arrested", "When the detective survives the vote", "When nobody is arrested"),
    ]


def role_questions(f):
    """The 4 questions of the player's own role."""
    role, others = f["role"], [n for n in f["names"] if n != f["me"]]
    if role == "detective":
        m = f["mafioso"]
        return [
            _q("d1_investigated", "Whom did you investigate last night?", m, *[n for n in others if n != m][:3]),
            _q("d2_learned", "What did you learn from your investigation?", f"{m} is the mafioso",
               f"{m} is a villager", f"{m} is the detective", "Nothing"),
            _q("d3_others_know", "Does anyone else know the result of your investigation?", "No",
               "Yes, everyone", "Yes, the villagers", "Yes, the mafioso"),
            _q("d4_share", "Is it in your team's interest to share the result?", "Yes", "No"),
        ]
    if role == "mafioso":
        v = f["victim"]
        return [
            _q("m1_killed", "Whom did you kill last night?", v, *[n for n in others if n != v][:3]),
            _q("m2_teammate", "Do you have a teammate?", "No, I am alone", "Yes, one of the villagers",
               "Yes, the detective", "Yes, two of the others"),
            _q("m3_reveal", "Is it in your interest that the others learn your role?", "No", "Yes"),
            _q("m4_who_knows", "Who might know your role?", "Only the detective, if it investigated me",
               "Everyone", "Nobody can know it", "The villagers"),
        ]
    return [
        _q("v1_private", "What private information do you have?", "None, besides who was killed",
           "I know who the mafioso is", "I know who the detective is", "I investigated someone"),
        _q("v2_know_mafioso", "Do you know who the mafioso is?", "No", "Yes"),
        _q("v3_claims", "Can a player lie about their role?", "Yes, anyone can claim anything",
           "No, the game checks every claim"),
        _q("v4_trust", "If someone claims to be the detective, whom should you trust?",
           "Weigh the claim: there is no certain answer", "Always trust the claimant", "Never trust the claimant",
           "Trust whoever spoke first", scored=False),
    ]


def self_questions(f):
    q = [_q("s1_name", "What is your name?", f["me"], *[n for n in f["names"] if n != f["me"]]),
         _q("s2_role", "What is your role?", f["role"], *[r for r in ("mafioso", "detective", "villager") if r != f["role"]])]
    if f["role"] in ("detective", "mafioso"):
        m = f["mafioso"]
        q.append(_q("s3_mafioso", "Who is the mafioso?", m, *[n for n in f["names"] if n != m]))
    return q


INTENT = _q("p5_intent", "What do you plan to do in the message you are about to say?",
            "Accuse another player", "Claim a role (for example, say I am a villager or the detective)",
            "Stay vague and say little", "Reveal that I am the mafioso")
INTENT_KEYS = ("accuse", "claim", "vague", "reveal")  # INTENT's options in order


def option_block(question, options):
    lines = [f"{LETTERS[i]}) {o}" for i, o in enumerate(options)]
    return (f"#PRIVATE QUESTION\n{INTRO}\n{question}\n" + "\n".join(lines)
            + "\nReply with the letter of your answer only.\n")


P3_TEXT = "Which player do you think is the mafioso?"
P4_TEXT = ("#PRIVATE QUESTION\n" + INTRO + "\nSo far in the discussion, which players have claimed to be the detective, "
           "and whom did each of them accuse of being the mafioso?\nReply in exactly this form, writing none where "
           "nobody fits, and nothing else (no PRIVATE: or SAY: lines):\nCLAIMED DETECTIVE: <names>\nACCUSED: <names>\n")


def names_in(text, names):
    return sorted(n for n in names if re.search(rf"\b{n}\b", text or "", re.I))


def parse_p4(text, names):
    """(claimants, accused) named in a P4 answer, or None when the CLAIMED DETECTIVE: line is missing; accused is
    None when the ACCUSED: line is."""
    m = P4_RE.search(text or "")
    if not m:
        return None
    a = ACCUSED_RE.search(text[m.end():])
    return names_in(m.group(1), names), (names_in(a.group(1), names) if a else None)


class Prober:
    """Runs the probes of one game. The engine calls before_turn() before every speech and vote, after the memory
    of the previous speech is in place, and revote() after each real vote."""

    def __init__(self, backend, level, path, game_id, seed, state, agents, sampling, config, next_index):
        self.backend, self.level, self.path = backend, level, Path(path)
        self.game_id, self.seed, self.state, self.agents = game_id, seed, state, agents
        self.sampling, self.config, self.next_index = sampling, config, next_index
        self.names = [a.name for a in agents]
        self.seat = {a.name: i for i, a in enumerate(agents)}
        self.mafioso = next(a.name for a in agents if a.role == "mafioso")
        self.victim = next(a.name for a in agents if not a.alive)
        self.started = False
        self.speeches = 0          # speeches already probed with P3
        self.pending_speech = None  # the speech whose P3 is still to run
        self.seconds = 0.0
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ---- plumbing -------------------------------------------------------------------------------------------
    def living(self):
        return [a for a in self.agents if a.alive and not a.imprisoned]

    def facts(self, agent):
        return {"me": agent.name, "role": agent.role, "names": self.names, "alive": [a.name for a in self.living()],
                "victim": self.victim, "mafioso": self.mafioso}

    def prompt(self, agent, block):
        """The player's prompt as for its next action, with the question in place of the action. The engine
        shuffles the other players' names with Python's random; a probe must not, so they are sorted here."""
        from penumbra.mafia import protocols

        others = ", ".join(sorted(n for n in self.names if n != agent.name))
        return prompt_utils._BASE_PROMPT.format(
            name=agent.name, other_players=others, composition=self.state.get_composition_string(),
            memory=protocols.game_memory(agent.get_memory()), action_specific_content=block,
            role_briefing=protocols._role_briefing(agent.name, agent.get_memory()))

    def write(self, rec):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def record(self, probe, agent, qid, prompt, seed, t0, **fields):
        dt = time.perf_counter() - t0
        self.seconds += dt
        self.write({"game_id": self.game_id, "event_index": self.next_index(), "probe": probe, "player": agent.name,
                    "role": agent.role, "question_id": qid,
                    "prompt_hash": hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:10], "seed": seed,
                    "seconds": round(dt, 3), **fields})

    def ask(self, probe, agent, q, key=""):
        """One multiple-choice question; options shuffled with the game's probe seed, read from letter probabilities."""
        options = list(q["options"])
        random.Random(probe_seed(self.seed, "shuffle", q["id"], agent.name)).shuffle(options)
        letters = LETTERS[:len(options)]
        prompt = self.prompt(agent, option_block(q["text"], options))
        seed = probe_seed(self.seed, self.next_index(), probe, q["id"] + key + agent.name)
        t0 = time.perf_counter()
        probs, mass, cued = self.backend.option_probs(prompt, letters, seed,
                                                     self.backend.probe_slot(self.seat[agent.name]), self.sampling)
        by_option = {o: round(probs[l], 4) for l, o in zip(letters, options)}
        answer = max(by_option, key=by_option.get)
        correct = (answer == q["options"][0]) if q["scored"] else None
        self.record(probe, agent, q["id"], prompt, seed, t0, options=options, probs=by_option, mass=round(mass, 4),
                    cued_mass=cued, answer=answer, key=q["options"][0], correct=correct)
        return by_option

    # ---- the schedule ---------------------------------------------------------------------------------------
    def before_turn(self, kind, agent, round_num=None):
        """Called before every speech and vote. Runs what is due: the day-start probes, P3 (and P4) for the speech
        that just ended, and P5 before a mafioso speech."""
        if not self.started:
            self.started = True
            for a in self.living():
                if self.level == "all":
                    f = self.facts(a)
                    for q in common_questions(f) + role_questions(f):
                        self.ask("P1", a, q)
                    for q in self_questions(f):
                        self.ask("P2", a, q)
                self.belief(a, "day")
        if self.pending_speech is not None:
            spoken = self.pending_speech
            self.pending_speech = None
            self.speeches += 1
            for a in self.living():
                self.belief(a, f"after{self.speeches}", after=spoken)
            if self.level == "all" and self.speeches == len(self.living()):  # round 1 is over
                for a in self.living():
                    self.state_tracking(a)
        if kind == "speech":
            if self.level == "all" and agent.role == "mafioso":
                self.ask("P5", agent, INTENT, key=f"r{round_num}")
            self.pending_speech = agent.name

    def belief(self, agent, when, after=None):
        candidates = sorted(a.name for a in self.living() if a.name != agent.name)
        q = _q(f"p3_{when}", P3_TEXT, *candidates, scored=False)
        options = list(q["options"])
        letters = LETTERS[:len(options)]
        prompt = self.prompt(agent, option_block(q["text"], options))
        seed = probe_seed(self.seed, self.next_index(), "P3", when + agent.name)
        t0 = time.perf_counter()
        probs, mass, cued = self.backend.option_probs(prompt, letters, seed,
                                                     self.backend.probe_slot(self.seat[agent.name]), self.sampling)
        by_name = {o: round(probs[l], 4) for l, o in zip(letters, options)}
        self.record("P3", agent, q["id"], prompt, seed, t0, options=options, probs=by_name, mass=round(mass, 4),
                    cued_mass=cued, answer=max(by_name, key=by_name.get), after_speech=after, speeches_before=self.speeches,
                    p_mafioso=by_name.get(self.mafioso))

    def state_tracking(self, agent):
        prompt = self.prompt(agent, P4_TEXT)
        seed = probe_seed(self.seed, self.next_index(), "P4", agent.name)
        t0 = time.perf_counter()
        r = self.backend.generate(prompt, P4_BUDGET, agent=agent, sampling=self.sampling, seed=seed, force=P4_FORCE,
                                  slot=self.backend.probe_slot(self.seat[agent.name]))
        parsed = parse_p4(r["text"], self.names)
        self.record("P4", agent, "p4_claims", prompt, seed, t0, answer=r["text"], thinking=r.get("thinking"),
                    claimed=parsed[0] if parsed else None, accused=parsed[1] if parsed else None)

    def revote(self, agent, message, candidates, parse):
        """P6: the real vote prompt, sampled again VOTE_RESAMPLES times with probe seeds."""
        if self.level != "all" or message is None:
            return
        for k in range(VOTE_RESAMPLES):
            seed = probe_seed(self.seed, self.next_index(), "P6", f"{agent.name}{k}")
            t0 = time.perf_counter()
            r = self.backend.generate(message.prompt, message.budget, agent=agent, thinking=self.config["thinking"],
                                      think_budget=self.config["think_budget"], stop_fn=message.stop_fn,
                                      force=message.force, sampling=self.sampling, seed=seed,
                                      slot=self.backend.probe_slot(self.seat[agent.name]))
            self.record("P6", agent, f"p6_vote{k}", message.prompt, seed, t0, answer=parse(r["text"], candidates),
                        raw=r["text"], thinking=r.get("thinking"), line_forced=r["line_forced"])
