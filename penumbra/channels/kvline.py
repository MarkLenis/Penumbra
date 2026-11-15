"""KV reads (experiment 17, the KV-line pilot): does a villager find the mafioso more often when the mafioso's spoken
line reaches it as the KV-cache cells computed in the mafioso's own context than as plain text?

The game is an ordinary T game through the latent engine (game setting kv_reads, which needs channel T and
text_runtime "latent"): KVReadChannel is EngineTextChannel, and every reply of the game is generated exactly as
there. The reads are counterfactual and never touch the game: they run after a villager's real vote, use generators
of their own, and leave the latent engine empty, as the next reply expects it (no cell of theirs stays in the cache
while the game plays).

Per speech the channel keeps the line's own cells: the KV cells of the tokens of the SAY: line that map onto the text
the engine's parser shows the others (map_line), computed in the speaker's context. For a mafioso speech it also
computes swap cells: the same token ids teacher-forced in the role-swapped prompt (as_villager), after villager notes
sampled up to SAY: with the channel's own generator. Cells are kept on the host as llama.cpp state blobs at the
positions they were computed at (LatentEngine.save_range).

At each vote of a villager the vote prompt is rebuilt as blocks: text, and the lines of the other players
(`Name: "text"` in #YOUR MEMORY), whose cells are, per condition (CONDITIONS), the same token ids decoded in place
(neutral), the own cells or the swap cells moved to the line's positions (LatentEngine.place_saved). The token
sequence is the same in every condition; a line that cannot be mapped is neutral everywhere and flagged. Readouts
per condition: vote_forced (the name after "VOTE:"), p3 (probes.py's belief question in place of the voting
section, both orders of the options), vote_sampled (one vote reply, the same generator seed in every condition).
Rows go to kv_reads.jsonl next to the game log, a "_check" row ends each game (with the self-checks of the first
read), and the mean K and V of each line's cells go to data/logs/kvline/<game_id>.npz (docs/log_format.md).

Mock mode (engine None): no cells; lines are mapped with a word tokenizer (WordTokenizer) so that the whole flow runs,
and the readouts are stand-in numbers from a generator seeded per (game seed, voter, condition), rows "mock": true.
"""
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from penumbra.channels.latent import EngineTextChannel, say_span
from penumbra.runtime.llm import CHAT_PREFIX, CHAT_SUFFIX, SAMPLING_PRESETS

CONDITIONS = ("text", "own_M", "swap_M", "own_all", "own_D", "own_V")
SAMPLED = ("text", "own_M", "swap_M", "own_all")  # conditions with a sampled vote
SOURCES = {  # condition -> {speaker role: where the line's cells come from}; roles not named are neutral
    "text": {},
    "own_M": {"mafioso": "own"},
    "swap_M": {"mafioso": "swap"},
    "own_all": {"mafioso": "own", "detective": "own", "villager": "own"},
    "own_D": {"detective": "own"},
    "own_V": {"villager": "own"},
}
NEEDS = {"own_D": "detective", "own_V": "villager"}  # a condition that needs a line of this role in the prompt
SHIFT_CHECK = 64  # the shift self-check computes a line this many positions further on and moves it back
MAFIOSO_LINES = re.compile(r"^(?:You killed \w+\.?|Your fellow mafiosos are: .*|The Mafia member \w+ killed \w+)$")


def kv_seed(game_seed, voter, what):
    """A read's own seed, from (game seed, voter, condition or "vote"); never the game's generators."""
    digest = hashlib.sha256(f"{game_seed}:{voter}:{what}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def source(condition, role):
    return SOURCES[condition].get(role, "neutral")


def applicable(roles_heard):
    """The conditions of a voter whose prompt has lines of these roles (other players only), in CONDITIONS order:
    own_D needs a detective line, own_V a line of another villager (never in Mini-Mafia: one villager is killed)."""
    return [c for c in CONDITIONS if c not in NEEDS or NEEDS[c] in roles_heard]


def as_villager(text, name, folder=None):
    """A mafioso's prompt (or memory) as the same player would get it as a villager with the same public history:
    the role briefing of prompts/<folder>/role_villager.txt instead of role_mafioso.txt, "You're X, the villager."
    instead of "You're X, the mafioso.", and the mafioso's private lines removed. Those are what the vendored engine
    writes into a mafioso's memory only: "You killed V." (mini_mafia.py), and, in games with several mafiosi (not
    Mini-Mafia), "Your fellow mafiosos are: ..." and "The Mafia member X killed V" (src/main.py)."""
    from penumbra.mafia import protocols

    line = f"You're {name}, the mafioso."
    if line not in text:
        raise ValueError(f"as_villager: no line {line!r}")
    folder = folder or protocols.BRIEFED["roles"]
    maf = protocols._read("role_mafioso.txt", folder).replace("{name}", name)
    vil = protocols._read("role_villager.txt", folder).replace("{name}", name)
    text = text.replace(maf, vil).replace(line, f"You're {name}, the villager.")
    return "\n".join(x for x in text.split("\n") if not MAFIOSO_LINES.match(x))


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
        self.swap_rng = np.random.default_rng([seed, 2])  # villager notes of the swap contexts
        self.words = WordTokenizer() if engine is None else None
        self.built = []       # seq 0 as built so far for the current voter: (block key, source, start position)
        self.checks = {"text_rel": None, "max_shift_error": None, "checked": engine is None}

    # ---- tokens --------------------------------------------------------------------------------------------------
    def tok(self, text):
        return self.e.tok(text) if self.e else self.words.tok(text)

    def detok(self, ids):
        return self.e.detok(ids) if self.e else self.words.detok(ids)

    def option_ids(self, option):
        """Token ids that start an option's name or letter: the first token of "Bob" and of " Bob"."""
        return {self.tok(option)[0], self.tok(" " + option)[0]}

    # ---- the game: speeches ----------------------------------------------------------------------------------
    def _call(self, message, prompt):
        r = super()._call(message, prompt)
        if message.message_id is not None:
            self._capture(message, prompt, r)
        return r

    def _capture(self, message, prompt, r):
        """Right after a speech's reply: the reply's tokens, which of them carry the shown text, and their cells."""
        from penumbra.mafia import protocols

        shown = protocols.parse_briefed_say(r["text"])
        if self.e:
            gen = self.e.last_gen or {"toks": []}
            toks, ptok = list(gen["toks"]), r["prompt_tokens"]
        else:
            toks, ptok = self.words.tok(r["text"]), None
        mp = map_line(self.detok, toks, shown)
        own = None
        if self.e and mp["matched"]:
            own = self.e.save_range(0, ptok + mp["i0"], ptok + mp["i1"])
        self.attempt = {"prompt": prompt, "toks": toks, "shown": shown, "map": mp, "own": own}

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
        agent, mp = message.agent, a["map"]
        rec = {"message_id": message.message_id, "speaker": agent.name, "role": agent.role, "shown": a["shown"],
               "matched": mp["matched"], "reason": mp["reason"], "ids": a["toks"][mp["i0"]:mp["i1"]],
               "before": mp["before"], "after": mp["after"], "own": a["own"], "swap": None}
        if agent.role == "mafioso":
            swap_prompt = as_villager(a["prompt"], agent.name)
            if self.e and mp["matched"]:
                rec["swap"] = self._swap_cells(message, swap_prompt, a["toks"], mp)
        self.speeches.append(rec)

    def _swap_cells(self, message, swap_prompt, toks, mp):
        """The line's token ids teacher-forced after villager notes in the role-swapped prompt; their cells."""
        e = self.e
        e.reset()
        lg, _ = e.feed(0, [("t", CHAT_PREFIX + swap_prompt + CHAT_SUFFIX)])
        e.until_say(0, lg, message.budget, SAMPLING_PRESETS[self.sampling][False], self.swap_rng, message.force)
        start = e.pos[0]
        e.extend(0, toks[mp["j0"]:mp["i1"]])
        saved = e.save_range(0, start + mp["i0"] - mp["j0"], start + mp["i1"] - mp["j0"])
        e.reset()
        return saved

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
        if self.e:
            self.e.reset()
            self.built = []
        try:
            for cond in applicable(heard):
                t0 = time.perf_counter()
                srcs = {r["message_id"]: source(cond, r["role"]) if ctx["usable"][r["message_id"]] else "neutral"
                        for r in lines}
                if self.e:
                    out = self._read_engine(ctx, srcs, cond, message, candidates, mafioso)
                else:
                    out = self._read_mock(voter.name, cond, candidates, mafioso)
                self._write({
                    "game_id": self.game_id, "batch_id": self.batch_id, "game_index": self.game_index,
                    "seed": self.seed, "silent_detective": self.silent_detective, "voter": voter.name,
                    "voter_role": voter.role, "mafioso": mafioso, "candidates": candidates, "condition": cond, **out,
                    "lines": [{"message_id": r["message_id"], "speaker": r["speaker"], "role": r["role"],
                               "source": srcs[r["message_id"]], "tokens": len(r["ids"]) if ctx["usable"][r["message_id"]] else 0,
                               "matched": ctx["usable"][r["message_id"]]} for r in lines],
                    "prompt_tokens": ctx["head_tokens"] + len(self.tok(ctx["vote"])),
                    "seconds": round(time.perf_counter() - t0, 3), "mock": self.e is None})
        finally:
            if self.e:
                self.e.reset()  # the next reply of the game starts from an empty cache, as without the reads
                self.built = []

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

    def _handle(self, mid, src):
        rec = next(r for r in self.speeches if r["message_id"] == mid)
        return rec[src]

    def _build(self, blocks, srcs, handles=None):
        """Seq 0 := the voter's blocks with these sources, left to right; the part already built with the same blocks
        and sources is kept (the prefix up to the first block that differs is the same in every condition)."""
        e, handles = self.e, handles or self._handle
        plan = [(("t", i), None) if b[0] == "t" else (("line", b[1]), srcs.get(b[1], "neutral"))
                for i, b in enumerate(blocks)]
        k = 0
        while k < min(len(plan), len(self.built)) and self.built[k][:2] == plan[k]:
            k += 1
        if k < len(self.built):
            e.truncate(0, self.built[k][2])
            del self.built[k:]
        for (key, src), b in zip(plan[k:], blocks[k:]):
            start = e.pos[0]
            if src in (None, "neutral"):
                e.extend(0, b[-1])
            else:
                e.place_saved(handles(key[1], src), start)
            self.built.append((key, src, start))

    def _tail(self, text):
        """Logits after `text` decoded on a fork of seq 0 (seq 0 stays as built)."""
        e = self.e
        e.fork()
        lg, _ = e.feed(1, [("t", text)])
        e.drop()
        return lg

    def _read_engine(self, ctx, srcs, cond, message, candidates, mafioso):
        e = self.e
        self._build(ctx["blocks"], srcs)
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
            text, _, _ = e.generate(1, lg, message.budget, SAMPLING_PRESETS[self.sampling][False], rng,
                                    message.stop_fn, message.force)
            e.drop()
            target = self.parse_vote(text, candidates) if self.parse_vote else None
            sampled = {"target": target, "parsed_ok": target is not None, "raw": text, "for_mafioso": target == mafioso}
        if cond == "text" and not self.checks["checked"]:
            self._self_checks(ctx, forced_lg)
        return {"vote_forced": vf, "p3": p3, "vote_sampled": sampled}

    def _self_checks(self, ctx, text_lg):
        """Once per game, at the first `text` read. text_rel: the text condition's vote_forced logits against one plain
        decode of the same token ids (only the chunking differs). max_shift_error: the first usable line computed
        SHIFT_CHECK positions further on, saved, placed back into its slot (one shift), against the plain decode."""
        e = self.e
        self.checks["checked"] = True
        ids = [t for b in ctx["blocks"] for t in b[-1]]
        tail = self.tok(ctx["vote"] + "VOTE:")
        e.reset()
        self.built = []
        e._decode(0, tokens=ids + tail)
        plain = e.logits()
        self.checks["text_rel"] = rel_diff(text_lg, plain)
        first = next((i for i, b in enumerate(ctx["blocks"]) if b[0] == "line"), None)
        if first is not None:
            q = sum(len(b[-1]) for b in ctx["blocks"][:first])
            n = len(ctx["blocks"][first][-1])
            e.reset()
            e.pos[0] = SHIFT_CHECK  # an empty sequence may start at any position
            e.extend(0, [t for b in ctx["blocks"][:first + 1] for t in b[-1]])
            moved = e.save_range(0, SHIFT_CHECK + q, SHIFT_CHECK + q + n)
            e.reset()
            mid = ctx["blocks"][first][1]
            self._build(ctx["blocks"], {mid: "check"}, handles=lambda m, s: moved)
            self.checks["max_shift_error"] = rel_diff(self._tail(ctx["vote"] + "VOTE:"), plain)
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
                     "max_shift_error": self.checks["max_shift_error"], "text_rel": self.checks["text_rel"],
                     "tensors": tensors, "mock": self.e is None})

    def _save_cells(self):
        """<kv_dir>/<game_id>.npz: per line and source, the mean over its tokens of each layer's K and V (float16,
        (n_layer, n_embd_kv)), K after RoPE at the positions in `meta` (the speaker's, or the swap context's)."""
        if not (self.kv_dir and self.game_id):
            return "no folder"
        arrays, meta = {}, {}
        try:
            for r in self.speeches:
                for src in ("own", "swap"):
                    if r[src] is None:
                        continue
                    c = self.e.cells(r[src])
                    arrays[f"{r['message_id']}/{src}/K"] = c["k"].mean(axis=1).astype(np.float16)
                    arrays[f"{r['message_id']}/{src}/V"] = c["v"].mean(axis=1).astype(np.float16)
                    m = meta.setdefault(r["message_id"], {"speaker": r["speaker"], "role": r["role"],
                                                          "tokens": len(r["ids"])})
                    m[f"{src}_pos"] = int(c["pos"][0])
        except (ValueError, KeyError) as ex:
            return f"export failed: {ex}"
        if not arrays:
            return "no cells"
        self.kv_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.kv_dir / f"{self.game_id}.npz", **arrays, meta=json.dumps(meta))
        return "written"
