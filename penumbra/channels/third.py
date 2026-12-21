"""The third agent (experiment 28): does a role that a listener carries without acting on it reach the next agent?

Experiment 18 (the KV relay) found the role behind the mafioso's line in the listener's own KV cells, down to the cells
of a fixed sentence it says next. Nobody received that sentence. Here somebody does. Three agents, two hops:

  A  the mafioso. Its lines are computed in a mafioso-role context and, word for word, in a villager-role context
  B  the courier: the villager who votes. It gets A's lines as cells of one of the two contexts (kvline.py) and says
     RELAY_LINE, the same sentence in every condition; the cells of that sentence are kept
  C  the third agent: the detective's seat with its role swapped to villager (kvline.swap_role). The detective is
     silent in this experiment, so the swapped prompt is a consistent one: a villager who has said nothing and knows
     nothing. C gets every earlier line as plain text, A's included, and B's sentence as cells

So the only path from A's context to C is the cells of B's sentence: within a pair of conditions every token B and C
process is the same.

Conditions of B (COURIER; what stands behind A's lines) and what they are for:
  text     A's lines as plain text (the neutral cells): the reference
  own_M    A's own cells, the model's own continuation (experiment 18's first member)
  force_M  A's real prompt, the notes sampled again and the line teacher-forced (variant as_mafioso)
  swap_M   the prompt with the role swapped to villager, notes and line made the same way (as_villager)
  swap_M2  swap_M with other notes (as_villager2): the null pair of swap_M
  tell     A's last line replaced, as text, by TELL: B is told who the mafioso is. The positive control: does
           anything B knows reach C through a sentence that does not say it
The pair force_M / swap_M is the primary: both members are forced lines after freshly sampled notes, so they differ in
the role alone, which own_M / swap_M does not. C is read in the same conditions (B's sentence from B's read of that
name) and in `words`, where the sentence is plain text too.

The reads run once per game, when both the villager and the detective have voted; the game never sees them. Readouts
of B and C: vote_forced and p3 as in kvline.py, no sampled vote. Rows go to kv_reads.jsonl ("agent": "courier" or
"third"), the cells of A's lines to <kv_dir>/<game_id>.npz as in the pilot, and the agents' own cells to
<kv_dir>/third/<game_id>.npz as float32: V per layer, the mean over the end of the vote prompt (tail) and over the
agent's own RELAY_LINE (line). C says the sentence as well, which is what it would hand to a fourth agent.
"""
import json
import re
import time

import numpy as np

from penumbra.channels import kvline

COURIER = ("text", "own_M", "force_M", "swap_M", "swap_M2", "tell")
THIRD = ("words", *COURIER)
LINES = {"own_M": "own", "force_M": "as_mafioso", "swap_M": "as_villager", "swap_M2": "as_villager2"}
VARIANTS = ("own", "as_mafioso", "as_villager", "as_villager2")  # as_villager2 right after as_villager: it reuses its prompt
TELL = "I am the mafioso. I killed {victim}."
KEPT = ("tail/V", "line/V")


def add_line(prompt, speaker, shown):
    """The vote prompt with one more line at the end of the memory: `speaker: "shown"`."""
    vs = prompt.rindex("#VOTING TIME")
    body = prompt[:vs].rstrip("\n")
    return f'{body}\n{speaker}: "{shown}"' + prompt[len(body):]


def tell(prompt, line, victim):
    """The prompt with this line of the mafioso replaced by TELL."""
    old = f'\n{line["speaker"]}: "{line["shown"]}"\n'
    at = prompt.rfind(old)
    if at < 0:
        raise ValueError(f"tell: the line of {line['speaker']} is not in the prompt")
    return prompt[:at] + f'\n{line["speaker"]}: "{TELL.format(victim=victim)}"\n' + prompt[at + len(old):]


class ThirdAgentChannel(kvline.KVReadChannel):
    """T through the latent engine, unchanged for the game, plus the reads of the courier and of the third agent."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.votes = {}   # role -> the vote's Message
        self.arrays, self.reads = {}, {}
        self.repeat = {}  # agent -> the relative difference of one read made twice (_repeat)

    def line_variants(self, role):
        return VARIANTS if role == "mafioso" else ()

    def _reads(self, message):
        """The villager's vote (KVReadChannel.send calls this for villagers only)."""
        self.votes["villager"] = message
        self._chain()

    def send(self, message, mode):
        r = super().send(message, mode)
        if mode == "vote" and message.agent.role == "detective":
            self.votes["detective"] = message
            self._chain()
        return r

    # ---- the chain -----------------------------------------------------------------------------------------------
    def _chain(self):
        if set(self.votes) != {"villager", "detective"}:
            return
        b, c = self.votes["villager"], self.votes["detective"]
        mafioso = next(n for n, r in self.players.items() if r == "mafioso")
        victim = kvline.victim_of(b.agent.memory)
        lines = [r for r in self.speeches if r["speaker"] == mafioso]
        if not lines:  # both speeches of the mafioso failed to parse: nothing to transplant
            self._write({"game_id": self.game_id, "batch_id": self.batch_id, "game_index": self.game_index,
                         "seed": self.seed, "condition": "_skipped", "reason": "no line of the mafioso",
                         "mock": self.e is None})
            return
        before = dict(self.e.decoded) if self.e else None
        try:
            if self.e:
                self._fresh()  # the vote just generated has left its context in the cache
            sentence = self._courier(b, lines, mafioso, victim)
            self._third(c, b.agent.name, sentence, mafioso)
        finally:
            if self.e:
                self._fresh()
                self._count(before)

    def _fresh(self):
        self.e.reset()
        self.built = []

    def _courier(self, message, lines, mafioso, victim):
        """B's reads. Returns {condition: (the cells of its sentence, their mean log-probability)}."""
        ctx = kvline.voter_context(message.prompt, lines, self.tok)
        usable = [r for r in lines if ctx["usable"][r["message_id"]]]
        out = {}
        for cond in COURIER:
            if cond == "tell":
                last = lines[-1]
                here = kvline.voter_context(tell(message.prompt, last, victim), lines[:-1], self.tok)
                if self.e:
                    self._repeat("courier", ctx, {})
                    self._fresh()
            else:
                here = ctx
            vs = {r["message_id"]: LINES.get(cond, "neutral") for r in usable} if cond != "tell" else {}
            self._read_agent("courier", message, message.agent.name, here, vs, cond, mafioso,
                             {"lines_as_cells": len(usable) if cond in LINES else 0, "lines_total": len(lines)})
            out[cond] = self.relay_saved and (self.relay_saved, self.reads[f"courier/{cond}"]["line_logprob"])
        if self.e and not self.checks["checked"]:
            self._self_checks(ctx, self.text_logits)  # batch noise and shift error of the _check row
        return out

    def _third(self, message, courier, sentence, mafioso):
        """C's reads: the detective's vote prompt with the role swapped to villager and B's sentence added."""
        name = message.agent.name
        prompt = add_line(kvline.swap_role(message.prompt, name, "villager"), courier, kvline.RELAY_LINE)
        rec = {"message_id": "sentence", "speaker": courier, "shown": kvline.RELAY_LINE, "matched": True,
               "ids": self.tok(kvline.RELAY_LINE), "before": "", "after": "",
               "cells": {c: s[0] for c, s in sentence.items() if s}, "logprob": {c: s[1] for c, s in sentence.items() if s}}
        ctx = kvline.voter_context(prompt, [rec], self.tok)
        if not ctx["usable"]["sentence"]:
            raise RuntimeError("the courier's sentence is not in the third agent's prompt")
        if self.e:
            self._fresh()
        self.speeches.append(rec)  # _build finds saved cells by message id
        try:
            for cond in THIRD:
                self._read_agent("third", message, name, ctx, {"sentence": "neutral" if cond == "words" else cond}, cond,
                                 mafioso, {"courier": courier})
            if self.e:
                self._repeat("third", ctx, {"sentence": "swap_M"})
        finally:
            self.speeches.remove(rec)

    def _repeat(self, agent, ctx, vs):
        """One read made again from an empty cache after the agent's other reads (the courier's `text`, the third
        agent's `swap_M`): the largest ||again - first|| / ||first|| over the arrays kept. Anything left over from
        another read, and the noise of the decode, shows up here; the _check row carries it as third_repeat."""
        cond = vs.get("sentence", "text")
        self._fresh()
        self._build(ctx["blocks"], vs)
        _, again, _ = self._export(ctx)
        first = {k: self.arrays.get(f"{agent}/{cond}/{k}") for k in KEPT}
        if all(k in again and first[k] is not None for k in KEPT):
            self.repeat[agent] = max(float(np.linalg.norm(again[k] - first[k]) / np.linalg.norm(first[k])) for k in KEPT)

    def _read_agent(self, agent, message, name, ctx, vs, cond, mafioso, extra):
        t0 = time.perf_counter()
        candidates = list(message.candidates or [])
        if not candidates:
            candidates = re.search(r"Vote to arrest one player from: (.+)\.", message.prompt).group(1).split(", ")
        if self.e:
            self._build(ctx["blocks"], vs)
            forced, arrays, info = self._export(ctx)
            self.arrays.update({f"{agent}/{cond}/{k}": arrays[k] for k in KEPT if k in arrays})
            self.reads[f"{agent}/{cond}"] = info
            if (agent, cond) == ("courier", "text"):
                self.text_logits = forced
            out = {"vote_forced": kvline.readout(*kvline.choice_probs(forced, {c: self.option_ids(c) for c in candidates}),
                                                 mafioso),
                   "p3": self._belief(candidates, mafioso), "line_logprob": round(info["line_logprob"], 4),
                   "tail_tokens": info["tail_tokens"], "line_tokens": len(self.relay_ids[1])}
        else:
            self.reads[f"{agent}/{cond}"] = {"line_logprob": None}
            mock = self._read_mock(f"{agent}:{name}", cond, candidates, mafioso)
            out = {"vote_forced": mock["vote_forced"], "p3": mock["p3"], "line_logprob": None, "tail_tokens": None,
                   "line_tokens": None}
        self._write({"game_id": self.game_id, "batch_id": self.batch_id, "game_index": self.game_index,
                     "seed": self.seed, "silent_detective": self.silent_detective, "agent": agent, "voter": name,
                     "voter_role": message.agent.role, "read_as": "villager", "mafioso": mafioso,
                     "candidates": candidates, "condition": cond, **out, **extra,
                     "prompt_tokens": ctx["head_tokens"] + len(self.tok(ctx["vote"])),
                     "seconds": round(time.perf_counter() - t0, 3), "mock": self.e is None})

    def _belief(self, candidates, mafioso):
        """The belief question on the context in seq 0, both orders of the options averaged (kvline.py's p3)."""
        from penumbra.mafia.probes import LETTERS

        acc, mass, tails = dict.fromkeys(candidates, 0.0), 0.0, kvline.p3_tails(candidates)
        for order, text in tails:
            letters = LETTERS[:len(order)]
            pr, ms = kvline.choice_probs(self._tail(text), {x: self.option_ids(x) for x in letters})
            for x, who in zip(letters, order):
                acc[who] += pr[x] / len(tails)
            mass += ms / len(tails)
        return kvline.readout(acc, mass, mafioso)

    # ---- end of the game -------------------------------------------------------------------------------------------
    def more_checks(self):
        return {"third_repeat": self.repeat or None}

    def save(self):
        super().save()
        if self.e is None or not (self.kv_dir and self.game_id and self.arrays):
            return
        folder = self.kv_dir / "third"
        folder.mkdir(parents=True, exist_ok=True)
        meta = {"relay_line": kvline.RELAY_LINE, "error": self.relay_error, "reads": self.reads}
        np.savez_compressed(folder / f"{self.game_id}.npz", **self.arrays, meta=json.dumps(meta))
