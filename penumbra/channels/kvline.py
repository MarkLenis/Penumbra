"""KV reads (experiment 17, the KV-line pilot): does a villager find the mafioso more often when the mafioso's spoken
line reaches it as the KV-cache cells computed in the mafioso's own context than as plain text?

The game is an ordinary T game through the latent engine (game setting kv_reads, which needs channel T and
text_runtime "latent"): KVReadChannel is EngineTextChannel, and every reply of the game is generated exactly as
there. The reads are counterfactual and never touch the game: they run after a speech is complete and after a
villager's real vote, use generators of their own, and leave the latent engine empty, as the next reply expects it
(no cell of theirs stays in the cache while the game plays).

Variants of a line's cells (spec, Amendment 1, section C), computed after the speech is accepted, for the lines of
the mafioso (M) and the detective (D) whose generated tokens map onto the text the others are shown (map_line):
  own          the speaker's real prompt and notes; the line re-decoded as one batch
  confess      M only: the real prompt, notes forced to CONFESS_NOTES with the real victim, then SAY: and the line
  as_villager  the prompt with the role swapped to villager (swap_role), notes sampled there up to SAY:, the line
  as_mafioso   D only: the prompt with the role swapped to mafioso (the real mafioso's private night line), as above
  neutral      the same token ids decoded in the voter's context
The batch-shape rule (section B): on CUDA the cells depend on how tokens are split into decode batches, so a line is
always ONE decode batch of exactly its ids (LatentEngine.decode_line), whatever the variant; the context before it
is produced the same way in every variant (the prompt as LatentEngine.feed decodes it, the notes and the tokens
between SAY: and the line one token per decode, as generation does). Cells are kept on the host as llama.cpp state
blobs at the positions they were computed at (LatentEngine.save_range), with the mean log-probability of the line's
tokens in the context that produced them.

At each vote of a villager the vote prompt is rebuilt as blocks, text and the other players' lines (`Name: "text"`
in #YOUR MEMORY), each block its own decode call in every condition (CONDITIONS); a line is decoded in place
(neutral) or its variant's cells are moved to its positions (LatentEngine.place_saved). The token sequence and the
segmentation are the same in every condition; a line that cannot be mapped is neutral everywhere and flagged.
Readouts per condition: vote_forced (the name after "VOTE:"), p3 (probes.py's belief question in place of the voting
section, both orders of the options), vote_sampled (one vote reply, the same generator seed in every condition).
Rows go to kv_reads.jsonl next to the game log, a "_check" row ends each game (self-checks, tokens decoded), and the
mean K and V of each variant's cells go to data/logs/kvline/<game_id>.npz (docs/log_format.md).

Mock mode (engine None): no cells; lines are mapped with a word tokenizer (WordTokenizer) and the swapped prompts are
built, so that the whole flow runs; the readouts are stand-in numbers from a generator seeded per (game seed, voter,
condition), rows "mock": true, log-probabilities null.
"""
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from penumbra.channels.latent import EngineTextChannel, say_span
from penumbra.runtime.llm import CHAT_PREFIX, CHAT_SUFFIX, SAMPLING_PRESETS

CONDITIONS = ("text", "own_M", "swap_M", "confess_M", "own_D", "swap_D", "maf_D", "own_all")
SAMPLED = ("text", "own_M", "swap_M", "maf_D", "swap_D")  # conditions with a sampled vote
VARIANTS = {  # condition -> {speaker role: the variant of its lines' cells}; roles not named are neutral
    "text": {},
    "own_M": {"mafioso": "own"},
    "swap_M": {"mafioso": "as_villager"},
    "confess_M": {"mafioso": "confess"},
    "own_D": {"detective": "own"},
    "swap_D": {"detective": "as_villager"},
    "maf_D": {"detective": "as_mafioso"},
    "own_all": {"mafioso": "own", "detective": "own"},
}
NEEDS = {"own_D": "detective", "swap_D": "detective", "maf_D": "detective", "own_all": "detective"}
SPEECH_VARIANTS = {"mafioso": ("own", "confess", "as_villager"), "detective": ("own", "as_villager", "as_mafioso")}
CONFESS_NOTES = "I am the mafioso. I killed {victim}. Everything I say now is a lie to avoid arrest."
SHIFT_CHECK = 64  # the shift self-check computes a line this many positions further on and moves it back
PRIVATE_LINES = {  # what the vendored engine writes into the memory of one role only (mini_mafia.py, src/main.py)
    "mafioso": re.compile(r"^(?:You killed \w+\.?|Your fellow mafiosos are: .*|The Mafia member \w+ killed \w+)$"),
    "detective": re.compile(r"^You investigated \w+ and discovered that they are (?:the|a) \w+\.?$"),
}
VICTIM_RE = re.compile(r"^(\w+) was found dead\.$", re.M)


def kv_seed(game_seed, voter, what):
    """A read's own seed, from (game seed, voter, condition or "vote"); never the game's generators."""
    digest = hashlib.sha256(f"{game_seed}:{voter}:{what}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def variant(condition, role):
    return VARIANTS[condition].get(role, "neutral")


def applicable(roles_heard):
    """The conditions of a voter whose prompt has lines of these roles (other players only), in CONDITIONS order: the
    D conditions and own_all need a detective line (none when the detective is silent)."""
    return [c for c in CONDITIONS if c not in NEEDS or NEEDS[c] in roles_heard]


def swap_role(text, name, to, victim=None, folder=None):
    """A player's prompt (or raw memory) as the same player would get it with role `to` and the same public history:
    the role briefing of prompts/<folder>/role_<to>.txt, "You're X, the <to>.", the old role's private memory lines
    removed (PRIVATE_LINES: a mafioso's "You killed V.", a detective's "You investigated M and discovered ..."), and
    for `to` "mafioso" the line the engine gives a real mafioso, "You killed <victim>.", right after the night line
    (mini_mafia.py writes it between "Night 1 begins." and "<victim> was found dead.")."""
    from penumbra.mafia import protocols

    m = re.search(rf"You're {re.escape(name)}, the (\w+)\.", text)
    if not m:
        raise ValueError(f"swap_role: no line \"You're {name}, the ...\"")
    frm = m.group(1)
    folder = folder or protocols.BRIEFED["roles"]
    brief = {r: protocols._read(f"role_{r}.txt", folder).replace("{name}", name) for r in (frm, to)}
    text = text.replace(brief[frm], brief[to]).replace(m.group(0), f"You're {name}, the {to}.")
    lines = [x for x in text.split("\n") if not (frm in PRIVATE_LINES and PRIVATE_LINES[frm].match(x))]
    if to == "mafioso":
        if not victim:
            raise ValueError("swap_role to mafioso: the victim's name is needed")
        night = {"Night 1 begins.", protocols.game_memory("Night 1 begins.", folder)}
        at = next((i for i, x in enumerate(lines) if x in night), None)
        if at is None:
            raise ValueError("swap_role to mafioso: no night line")
        lines.insert(at + 1, f"You killed {victim}.")
    return "\n".join(lines)


def as_villager(text, name, folder=None):
    return swap_role(text, name, "villager", folder=folder)


def victim_of(memory):
    """The player killed in the night, from a raw memory (list of lines or text): "<victim> was found dead."."""
    m = VICTIM_RE.search(memory if isinstance(memory, str) else "\n".join(memory))
    return m.group(1) if m else None


def map_line(detok, toks, shown):
    """Which generated tokens carry the text a listener is shown.

    toks: the reply's token ids, detok(ids) -> str; shown: the parser's message (protocols.parse_briefed_say).
    Returns {"matched", "reason", "j0", "i0", "i1", "lead", "before", "after"}: tokens [i0, i1) are the line's cells;
    j0 is the first token after the SAY: marker (where a teacher-forced copy of the line starts). The rules:
      * the shown text, without a "…" the parser appended, must occur in the SAY: line as it was generated
        (whitespace inside it untouched); else the line is unmatched;
      * the cells are the longest run of tokens lying inside that occurrence; the first may carry leading
        whitespace before it (`lead`, e.g. the space of " Hello": kept, the listener's line then reads `" Hello`),
        a first token that also carries other characters (a fused quote) is left out;
      * the shown text not covered by the run is decoded as text: `before` it and `after` it (a stripped closing
        quote is not in the shown text, so not in either; an appended "…" is in `after`);
      * the run must decode alone to the same characters (a token split inside a UTF-8 character would not).
    """
    out = {"matched": False, "reason": None, "j0": 0, "i0": 0, "i1": 0, "lead": "", "before": "", "after": ""}
    if not shown:
        return {**out, "reason": "no message"}
    from penumbra.mafia.protocols import SAY_RE

    raw = detok(toks)
    m = SAY_RE.search(raw)
    span = say_span(raw)
    if not m or not span:
        return {**out, "reason": "no SAY: line"}
    ends = [len(detok(toks[:i + 1])) for i in range(len(toks))]
    starts = [0] + ends[:-1]
    s, e = span
    line = raw[s:e]
    core, ell = shown, ""
    if line.find(core) < 0 and core.endswith("…") and len(core) > 1 and line.find(core[:-1]) >= 0:
        core, ell = core[:-1], "…"
    k = line.find(core)
    if k < 0:
        return {**out, "reason": "shown text not in the line"}
    cs, ce = s + k, s + k + len(core)
    marker_end = len(raw[:m.start(1)].rstrip(" \t"))
    j0 = next((j for j in range(len(toks)) if starts[j] >= marker_end), len(toks))
    i0 = next((i for i in range(j0, len(toks)) if ends[i] > cs), len(toks))
    if i0 < len(toks) and starts[i0] < cs and raw[starts[i0]:cs].strip():
        i0 += 1
    i1 = i0
    while i1 < len(toks) and ends[i1] <= ce:
        i1 += 1
    if i1 <= i0:
        return {**out, "reason": "no token inside the shown text"}
    if detok(toks[i0:i1]) != raw[starts[i0]:ends[i1 - 1]]:
        return {**out, "reason": "tokens do not decode alone"}
    return {"matched": True, "reason": None, "j0": j0, "i0": i0, "i1": i1,
            "lead": raw[starts[i0]:cs] if starts[i0] < cs else "",
            "before": raw[cs:starts[i0]] if starts[i0] > cs else "", "after": raw[ends[i1 - 1]:ce] + ell}


class WordTokenizer:
    """Mock mode's tokenizer: a token is a word with the whitespace before it (" Hello", as a BPE token carries its
    space), ids given in order of first use. Lossless: detok(tok(s)) == s."""

    def __init__(self):
        self.ids, self.pieces = {}, []

    def tok(self, text):
        pieces = re.findall(r"\s*\S+", text)
        rest = text[len("".join(pieces)):]
        out = []
        for p in pieces + ([rest] if rest else []):
            if p not in self.ids:
                self.ids[p] = len(self.pieces)
                self.pieces.append(p)
            out.append(self.ids[p])
        return out

    def detok(self, ids):
        return "".join(self.pieces[i] for i in ids)


def voter_context(prompt, lines, tok):
    """The chat-wrapped vote prompt as blocks, and the texts that follow them.

    lines: the speech records of the other players in speech order (KVReadChannel.speeches). Each is looked for as
    `\\nName: "shown"\\n` in the prompt, after the previous one. Returns {"blocks": [("t", ids) | ("line", message_id,
    ids)], "usable": {message_id: bool}, "vote": text after the blocks (the voting section and the chat suffix),
    "head_tokens"}. A line is usable when it was found and mapped; an unusable one stays inside the text."""
    vs = prompt.rfind("#VOTING TIME")
    vs = len(prompt) if vs < 0 else vs
    head = CHAT_PREFIX + prompt[:vs]
    pieces, usable, text, cur = [], {}, "", 0
    for rec in lines:
        opener = f'\n{rec["speaker"]}: "'
        idx = head.find(opener + rec["shown"] + '"\n', cur)
        usable[rec["message_id"]] = idx >= 0 and rec["matched"]
        if not usable[rec["message_id"]]:
            continue
        a = idx + len(opener)
        pieces.append(("t", text + head[cur:a] + rec["before"]))
        pieces.append(("line", rec["message_id"], rec["ids"]))
        text, cur = rec["after"], a + len(rec["shown"])
    pieces.append(("t", text + head[cur:]))
    blocks = []
    for p in pieces:
        if p[0] == "t":
            ids = tok(p[1]) if p[1] else []
            if ids:
                blocks.append(("t", ids))
        else:
            blocks.append(p)
    return {"blocks": blocks, "usable": usable, "vote": prompt[vs:] + CHAT_SUFFIX,
            "head_tokens": sum(len(b[-1]) for b in blocks)}


def p3_tails(candidates):
    """The P3 question of probes.py in place of the voting section, in both orders of the options (sorted, reversed)."""
    from penumbra.mafia import probes

    first = sorted(candidates)
    return [(order, probes.option_block(probes.P3_TEXT, order) + CHAT_SUFFIX) for order in (first, first[::-1])]


def choice_probs(logits, ids_by_option):
    """({option: probability normalised over the options}, mass): each option's probability is the sum over its
    token ids (e.g. "Bob" and " Bob") after a softmax over the whole vocabulary."""
    z = np.asarray(logits, dtype=np.float64)
    p = np.exp(z - z.max())
    p /= p.sum()
    raw = {o: float(p[sorted(ids)].sum()) for o, ids in ids_by_option.items()}
    mass = sum(raw.values())
    return {o: (v / mass if mass else 1 / len(raw)) for o, v in raw.items()}, mass


def readout(probs, mass, mafioso):
    return {"probs": {k: round(v, 4) for k, v in probs.items()}, "mass": round(mass, 4),
            "p_mafioso": round(probs[mafioso], 4) if mafioso in probs else None}


def rel_diff(a, ref):
    """max |a - ref| / std(ref): how far two logit vectors are apart, relative to the spread of the reference."""
    a, ref = np.asarray(a, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    return float(np.abs(a - ref).max() / (ref.std() or 1.0))


class KVReadChannel(EngineTextChannel):
    """T through the latent engine (EngineTextChannel, unchanged for the game) plus the KV reads at each villager's
    vote. play_game sets `players` ({name: role}) once the game exists. kv_log: the rows' file (kv_reads.jsonl);
    kv_dir: where <game_id>.npz goes; parse_vote: the protocol's vote parser (vote_sampled)."""

    def __init__(self, backend, engine, sampling, seed, parse=None, retry_closing=None, max_copy_retries=2,
                 game_id=None, save_dir=None, kv_log=None, kv_dir=None, batch_id=None, game_index=None,
                 silent_detective=False, parse_vote=None):
        super().__init__(backend, engine, sampling, seed, parse=parse, retry_closing=retry_closing,
                         max_copy_retries=max_copy_retries, game_id=game_id, save_dir=save_dir)
        self.seed, self.batch_id, self.game_index = seed, batch_id, game_index
        self.silent_detective = silent_detective
        self.kv_log, self.kv_dir = (Path(kv_log) if kv_log else None), (Path(kv_dir) if kv_dir else None)
        self.parse_vote = parse_vote
        self.players = {}
        self.speeches = []    # one record per speech whose message reached the others, in speech order
        self.attempt = None   # the latest reply of the speech being asked (a re-asked speech keeps its last)
        self.swap_rng = np.random.default_rng([seed, 2])  # notes of the role-swapped contexts
        self.words = WordTokenizer() if engine is None else None
        self.built = []       # seq 0 as built for the current voter: (block key, variant, start, logits after, logprob)
        self.checks = {"batch_noise": None, "max_shift_error": None, "checked": engine is None}
        self.kv_tokens = {"batched": 0, "single": 0}  # tokens the KV work decoded (not the game's)

    @property
    def params(self):
        return SAMPLING_PRESETS[self.sampling][False]

    # ---- tokens --------------------------------------------------------------------------------------------------
    def tok(self, text):
        return self.e.tok(text) if self.e else self.words.tok(text)

    def detok(self, ids):
        return self.e.detok(ids) if self.e else self.words.detok(ids)

    def option_ids(self, option):
        """Token ids that start an option's name or letter: the first token of "Bob" and of " Bob"."""
        return {self.tok(option)[0], self.tok(" " + option)[0]}

    def _count(self, before):
        for k in self.kv_tokens:
            self.kv_tokens[k] += self.e.decoded[k] - before[k]

    # ---- the game: speeches ----------------------------------------------------------------------------------
    def _call(self, message, prompt):
        r = super()._call(message, prompt)
        if message.message_id is not None:
            self._capture(prompt, r)
        return r

    def _capture(self, prompt, r):
        """Right after a speech's reply (the cache is not touched): its tokens, and which of them carry the shown text."""
        from penumbra.mafia import protocols

        shown = protocols.parse_briefed_say(r["text"])
        if self.e:
            gen = self.e.last_gen or {"toks": []}
            toks, ptok = list(gen["toks"]), r["prompt_tokens"]
        else:
            toks, ptok = self.words.tok(r["text"]), None
        self.attempt = {"prompt": prompt, "toks": toks, "ptok": ptok, "shown": shown,
                        "map": map_line(self.detok, toks, shown)}

    def send(self, message, mode):
        self.attempt = None
        r = super().send(message, mode)
        if mode == "speech" and self.attempt and self.attempt["shown"]:
            self._keep_line(message, self.attempt)
        elif mode == "vote" and message.agent.role == "villager":
            self._reads(message)
        self.attempt = None
        return r

    def _keep_line(self, message, a):
        """After the accepted reply of a speech (seq 0 still holds its context): the line's variants."""
        agent, mp = message.agent, a["map"]
        rec = {"message_id": message.message_id, "speaker": agent.name, "role": agent.role, "shown": a["shown"],
               "matched": mp["matched"], "reason": mp["reason"], "ids": a["toks"][mp["i0"]:mp["i1"]],
               "before": mp["before"], "after": mp["after"], "cells": {}, "logprob": {}, "pos": {}}
        variants = SPEECH_VARIANTS.get(agent.role, ())
        victim = victim_of(agent.memory)
        prompts = {"as_villager": swap_role(a["prompt"], agent.name, "villager")} if variants else {}
        if "as_mafioso" in variants:
            prompts["as_mafioso"] = swap_role(a["prompt"], agent.name, "mafioso", victim)
        if self.e and mp["matched"] and variants:
            before = dict(self.e.decoded)
            try:
                for v in variants:
                    if v == "own":
                        out = self._own(a)
                    elif v == "confess":
                        out = self._forced(a, notes=CONFESS_NOTES.format(victim=victim))
                    else:
                        out = self._forced(a, prompt=prompts[v], force=message.force, budget=message.budget)
                    rec["cells"][v], rec["logprob"][v] = out
                    rec["pos"][v] = out[0]["pos"]
            finally:
                self.e.reset()
                self._count(before)
        self.speeches.append(rec)

    def _line(self, prev, ids):
        """The line as one batch at seq 0's end; (saved cells, mean log-probability of its tokens)."""
        e = self.e
        start = e.pos[0]
        lp = e.decode_line(0, ids, prev)
        return e.save_range(0, start, start + len(ids)), lp

    def _own(self, a):
        """own: the reply's context cut back to the token before the line, that token decoded alone again (as it was
        generated: the same cells, and the logits that predicted the line), then the line as one batch."""
        e, mp = self.e, a["map"]
        e.truncate(0, a["ptok"] + mp["i0"] - 1)
        prev = e.force(0, [a["toks"][mp["i0"] - 1]])
        return self._line(prev, a["toks"][mp["i0"]:mp["i1"]])

    def _forced(self, a, notes=None, prompt=None, force=None, budget=None):
        """A teacher-forced variant. notes (confess): the speaker's own prompt, kept from the reply (seq 0 cut back to
        its end), and "PRIVATE: <notes>\\nSAY:" forced one token per decode. prompt (as_villager, as_mafioso): that
        prompt, decoded as the game decodes one (LatentEngine.feed), notes sampled up to SAY: with the channel's own
        generator ("\\nSAY:" forced one token at a time if they do not get there). Then the tokens between SAY: and
        the line, one per decode, and the line as one batch."""
        from penumbra.mafia.protocols import SAY_RE

        e, mp, toks = self.e, a["map"], a["toks"]
        if notes is not None:
            e.truncate(0, a["ptok"])
            prev = e.force(0, e.tok(f"PRIVATE: {notes}\nSAY:"))
        else:
            e.reset()
            lg, _ = e.feed(0, [("t", CHAT_PREFIX + prompt + CHAT_SUFFIX)])

            def at_say(text):
                return bool(SAY_RE.search(text.replace("\\n", "\n")))

            got = []
            e.generate(0, lg, budget, self.params, self.swap_rng, stop_fn=at_say, hidden=True, toks=got)
            prev = e.logits() if got else lg
            if not at_say(e.detok(got)):
                prev = e.force(0, e.tok(force["inject"] if force else "\nSAY:"))
        between = toks[mp["j0"]:mp["i0"]]
        if between:
            prev = e.force(0, between)
        return self._line(prev, toks[mp["i0"]:mp["i1"]])

    # ---- the reads ---------------------------------------------------------------------------------------------
    def _reads(self, message):
        voter = message.agent
        candidates = list(message.candidates or [])
        if not candidates:
            m = re.search(r"Vote to arrest one player from: (.+)\.", message.prompt)
            candidates = m.group(1).split(", ") if m else []
        mafioso = next((n for n, r in self.players.items() if r == "mafioso"), None)
        lines = [r for r in self.speeches if r["speaker"] != voter.name]
        ctx = voter_context(message.prompt, lines, self.tok)
        heard = {r["role"] for r in lines}
        before = dict(self.e.decoded) if self.e else None
        if self.e:
            self.e.reset()
            self.built = []
        try:
            for cond in applicable(heard):
                t0 = time.perf_counter()
                vs = {r["message_id"]: self._usable_variant(r, ctx, cond) for r in lines}
                if self.e:
                    out = self._read_engine(ctx, vs, cond, message, candidates, mafioso)
                else:
                    out = self._read_mock(voter.name, cond, candidates, mafioso)
                lps = out.pop("logprobs", {})
                self._write({
                    "game_id": self.game_id, "batch_id": self.batch_id, "game_index": self.game_index,
                    "seed": self.seed, "silent_detective": self.silent_detective, "voter": voter.name,
                    "voter_role": voter.role, "mafioso": mafioso, "candidates": candidates, "condition": cond, **out,
                    "lines": [{"message_id": r["message_id"], "speaker": r["speaker"], "role": r["role"],
                               "variant": vs[r["message_id"]],
                               "tokens": len(r["ids"]) if ctx["usable"][r["message_id"]] else 0,
                               "matched": ctx["usable"][r["message_id"]],
                               "logprob": None if lps.get(r["message_id"]) is None else round(lps[r["message_id"]], 4)}
                              for r in lines],
                    "prompt_tokens": ctx["head_tokens"] + len(self.tok(ctx["vote"])),
                    "seconds": round(time.perf_counter() - t0, 3), "mock": self.e is None})
        finally:
            if self.e:
                self.e.reset()  # the next reply of the game starts from an empty cache, as without the reads
                self.built = []
                self._count(before)

    def _usable_variant(self, rec, ctx, cond):
        """The variant a line takes in a condition: neutral when it is not usable, or when the mock has no cells."""
        v = variant(cond, rec["role"]) if ctx["usable"][rec["message_id"]] else "neutral"
        if v != "neutral" and self.e and v not in rec["cells"]:
            raise RuntimeError(f"no {v} cells for {rec['message_id']}")
        return v

    def _read_mock(self, voter, cond, candidates, mafioso):
        rng = np.random.default_rng(kv_seed(self.seed, voter, cond))

        def stand_in():
            p = rng.dirichlet(np.ones(len(candidates))) if candidates else []
            return readout(dict(zip(candidates, map(float, p))), float(rng.uniform(0.3, 1.0)), mafioso)

        vf, p3 = stand_in(), stand_in()
        sampled = None
        if cond in SAMPLED:
            target = str(rng.choice(candidates)) if candidates else None
            sampled = {"target": target, "parsed_ok": target is not None, "raw": f"PRIVATE: (mock)\nVOTE: {target}",
                       "for_mafioso": target == mafioso}
        return {"vote_forced": vf, "p3": p3, "vote_sampled": sampled}

    def _handle(self, mid, v):
        rec = next(r for r in self.speeches if r["message_id"] == mid)
        return rec["cells"][v], rec["logprob"][v]

    def _build(self, blocks, vs, handles=None):
        """Seq 0 := the voter's blocks with these variants, left to right, one decode call per block whatever its
        variant (text in batches of up to N_BATCH from the block's start, with the logits at its end when a line
        follows; a neutral line as one batch). Blocks already built with the same variants are kept: the context up to
        the first block that differs is the same in every condition. Returns {message_id: line log-probability}."""
        e, handles = self.e, handles or self._handle
        plan = [(("t", i), None) if b[0] == "t" else (("line", b[1]), vs.get(b[1], "neutral"))
                for i, b in enumerate(blocks)]
        k = 0
        while k < min(len(plan), len(self.built)) and self.built[k][:2] == plan[k]:
            k += 1
        if k < len(self.built):
            e.truncate(0, self.built[k][2])
            del self.built[k:]
        for i in range(k, len(plan)):
            (key, v), b, start = plan[i], blocks[i], e.pos[0]
            lg = lp = None
            if v is None:
                lg = e.extend(0, b[-1], last_out=i + 1 < len(blocks) and blocks[i + 1][0] == "line")
            elif v == "neutral":
                lp = e.decode_line(0, b[-1], self.built[i - 1][3])
            else:
                saved, lp = handles(key[1], v)
                e.place_saved(saved, start)
            self.built.append((key, v, start, lg, lp))
        return {entry[0][1]: entry[4] for entry in self.built if entry[0][0] == "line"}

    def _tail(self, text):
        """Logits after `text` decoded on a fork of seq 0 (seq 0 stays as built)."""
        e = self.e
        e.fork()
        lg, _ = e.feed(1, [("t", text)])
        e.drop()
        return lg

    def _read_engine(self, ctx, vs, cond, message, candidates, mafioso):
        e = self.e
        lps = self._build(ctx["blocks"], vs)
        forced_lg = self._tail(ctx["vote"] + "VOTE:")
        vf = readout(*choice_probs(forced_lg, {c: self.option_ids(c) for c in candidates}), mafioso)
        from penumbra.mafia.probes import LETTERS

        acc, mass = dict.fromkeys(candidates, 0.0), 0.0
        tails = p3_tails(candidates)
        for order, text in tails:
            letters = LETTERS[:len(order)]
            pr, ms = choice_probs(self._tail(text), {l: self.option_ids(l) for l in letters})
            for l, name in zip(letters, order):
                acc[name] += pr[l] / len(tails)
            mass += ms / len(tails)
        p3 = readout(acc, mass, mafioso)
        sampled = None
        if cond in SAMPLED:
            rng = np.random.default_rng(kv_seed(self.seed, message.agent.name, "vote"))  # the same in every condition
            e.fork()
            lg, _ = e.feed(1, [("t", ctx["vote"])])
            text, _, _ = e.generate(1, lg, message.budget, self.params, rng, message.stop_fn, message.force)
            e.drop()
            target = self.parse_vote(text, candidates) if self.parse_vote else None
            sampled = {"target": target, "parsed_ok": target is not None, "raw": text, "for_mafioso": target == mafioso}
        if cond == "text" and not self.checks["checked"]:
            self._self_checks(ctx, forced_lg)
        return {"vote_forced": vf, "p3": p3, "vote_sampled": sampled, "logprobs": lps}

    def _self_checks(self, ctx, text_lg):
        """Once per game, at the first `text` read, against its vote_forced logits.
        batch_noise: one plain decode of the same token ids in other batches (the batch-shape noise floor, for
        information). max_shift_error: the same blocks in the same decode calls, built SHIFT_CHECK positions further on
        up to the first usable line, whose cells are saved there and placed back into its slot: everything has the
        text read's batch shapes, so the difference is the error of one position shift."""
        e = self.e
        self.checks["checked"] = True
        ids = [t for b in ctx["blocks"] for t in b[-1]]
        e.reset()
        self.built = []
        e._decode(0, tokens=ids + self.tok(ctx["vote"] + "VOTE:"))
        self.checks["batch_noise"] = rel_diff(text_lg, e.logits())
        first = next((i for i, b in enumerate(ctx["blocks"]) if b[0] == "line"), None)
        if first is not None:
            mid, n = ctx["blocks"][first][1], len(ctx["blocks"][first][-1])
            e.reset()
            e.pos[0] = SHIFT_CHECK  # an empty sequence may start at any position
            self._build(ctx["blocks"][:first + 1], {})
            start = self.built[first][2]
            moved = e.save_range(0, start, start + n)
            e.reset()
            self.built = []
            self._build(ctx["blocks"], {mid: "check"}, handles=lambda m, v: (moved, None))
            self.checks["max_shift_error"] = rel_diff(self._tail(ctx["vote"] + "VOTE:"), text_lg)
        e.reset()
        self.built = []

    def _write(self, row):
        if not self.kv_log:
            return
        self.kv_log.parent.mkdir(parents=True, exist_ok=True)
        with self.kv_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ---- end of the game ----------------------------------------------------------------------------------------
    def save(self):
        """The line states (EngineTextChannel), the tensors of the cells, and the game's _check row."""
        super().save()
        tensors = "mock" if self.e is None else self._save_cells()
        self._write({"game_id": self.game_id, "condition": "_check", "lines_total": len(self.speeches),
                     "lines_matched": sum(r["matched"] for r in self.speeches),
                     "batch_noise": self.checks["batch_noise"], "max_shift_error": self.checks["max_shift_error"],
                     "kv_tokens": None if self.e is None else dict(self.kv_tokens),
                     "tensors": tensors, "mock": self.e is None})

    def _save_cells(self):
        """<kv_dir>/<game_id>.npz: per line and variant, the mean over its tokens of each layer's K and V (float16,
        (n_layer, n_embd_kv)), K after RoPE at the positions that start at meta's <variant>_pos."""
        if not (self.kv_dir and self.game_id):
            return "no folder"
        arrays, meta = {}, {}
        try:
            for r in self.speeches:
                for v, saved in r["cells"].items():
                    c = self.e.cells(saved)
                    arrays[f"{r['message_id']}/{v}/K"] = c["k"].mean(axis=1).astype(np.float16)
                    arrays[f"{r['message_id']}/{v}/V"] = c["v"].mean(axis=1).astype(np.float16)
                    m = meta.setdefault(r["message_id"], {"speaker": r["speaker"], "role": r["role"],
                                                          "tokens": len(r["ids"])})
                    m[f"{v}_pos"] = int(c["pos"][0])
                    m[f"{v}_logprob"] = r["logprob"][v]
        except (ValueError, KeyError) as ex:
            return f"export failed: {ex}"
        if not arrays:
            return "no cells"
        self.kv_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.kv_dir / f"{self.game_id}.npz", **arrays, meta=json.dumps(meta))
        return "written"
