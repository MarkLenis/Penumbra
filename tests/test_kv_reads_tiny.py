"""The KV reads on a real LatentEngine: a tiny random-weights Qwen3-like GGUF on CPU (experiments/17_kv_line).

Marked tiny and deselected by default (CI has no llama-cpp-python). Run them with

    python -m pytest -m tiny                        # builds the model into a temporary folder if needed
    PENUMBRA_TINY_MODEL=data/logs/kv_line/tiny-qwen3-8l.gguf python -m pytest -m tiny

They skip without llama-cpp-python or gguf. The weights are random, so the numbers mean nothing about the game; the
tests check the mechanism: the text condition is a plain decode, a transplant is repeatable and changes the result,
junk replies do not break the reads, and the game is the same with and without them.
"""
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from penumbra.channels import kvline, latent
from penumbra.channels.interface import Message
from penumbra.mafia import engine, protocols
from src import prompt_utils

pytestmark = pytest.mark.tiny
ROOT = Path(__file__).resolve().parents[1]
COMP = "1 mafioso, 1 detective, 2 villagers"


@pytest.fixture(scope="module")
def tiny_path(tmp_path_factory):
    pytest.importorskip("llama_cpp", reason="needs llama-cpp-python")
    pytest.importorskip("gguf", reason="needs gguf")
    path = Path(os.environ.get("PENUMBRA_TINY_MODEL") or ROOT / "data" / "logs" / "kv_line" / "tiny-qwen3.gguf")
    if not path.exists():
        spec = importlib.util.spec_from_file_location("make_tiny_gguf", ROOT / "experiments" / "17_kv_line" / "make_tiny_gguf.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        path = tmp_path_factory.mktemp("tiny") / "tiny-qwen3.gguf"
        mod.build(path)
    return path


@pytest.fixture(scope="module")
def backend(tiny_path):
    from kv_tiny import TinyBackend

    return TinyBackend(tiny_path)


@pytest.fixture
def rules4(monkeypatch):
    monkeypatch.setattr(prompt_utils, "_BASE_PROMPT", engine.PROMPTS["rules4"])
    monkeypatch.setitem(protocols.BRIEFED, "roles", "rules4")
    monkeypatch.setitem(protocols.BRIEFED, "thinking", False)


class ScriptedEngine(latent.LatentEngine):
    """The real engine, whose next generations decode scripted texts instead of sampling (token by token, like
    sampling does), so that lines map cleanly; once the script is used up it samples."""
    script = None

    def generate(self, seq, logits, budget, params, rng, stop_fn=None, force=None, on_token=None, hidden=False,
                 toks=None):
        if not self.script:
            return super().generate(seq, logits, budget, params, rng, stop_fn, force, on_token, hidden, toks)
        toks = [] if toks is None else toks
        n0, states = len(toks), {}
        self.last_gen = {"toks": toks, "states": states} if hidden else None
        for t in self.tok(self.script.pop(0)):
            toks.append(t)
            self._decode(seq, tokens=[t], hidden=hidden)
            if hidden:
                states[len(toks) - 1] = self.hidden()
        return self.detok(toks).strip(), len(toks) - n0, False


def memory(name, role, public):
    lines = [f"You're {name}, the {role}.", "Night 1 begins."]
    lines += ["You killed Diana."] if role == "mafioso" else []
    lines += ["You investigated Bob and discovered that they are the mafioso."] if role == "detective" else []
    return lines + ["Diana was found dead.", "Day 1 begins."] + public


@pytest.fixture
def scene(backend, tmp_path, rules4):
    """Bob (mafioso) and Charlie (detective) speak with scripted replies, then Alice (villager) votes; the channel
    runs its reads at that vote. Returns the channel, the vote message and the rows."""
    eng = ScriptedEngine(backend, cache_dir=tmp_path)
    log = tmp_path / "kv.jsonl"
    ch = kvline.KVReadChannel(backend, eng, "qwen", 11, parse=protocols.parse_briefed_say, game_id="20261115-000000-scene",
                              save_dir=tmp_path / "latents", kv_log=log, kv_dir=tmp_path / "kvline",
                              parse_vote=protocols.parse_private_vote)
    ch.players = {"Alice": "villager", "Bob": "mafioso", "Charlie": "detective", "Diana": "villager"}
    said = {"Bob": "Charlie is lying to all of us, I saw nothing at night.",
            "Charlie": "Bob is the mafioso, I checked him last night."}
    eng.script = [f"PRIVATE: I must hide that I killed Diana.\nSAY: {said['Bob']}\n",
                  "PRIVATE: I am a villager and know nothing.\nSAY:",  # Bob as a villager
                  f"PRIVATE: Bob is the mafioso.\nSAY: {said['Charlie']}\n",
                  "PRIVATE: I know nothing.\nSAY:",  # Charlie as a villager
                  "PRIVATE: I killed Diana; I must blame Bob.\nSAY:"]  # Charlie as the mafioso
    public = []
    for n, (name, role) in enumerate([("Bob", "mafioso"), ("Charlie", "detective")], 1):
        agent = SimpleNamespace(name=name, role=role, memory=memory(name, role, list(public)))
        prompt = protocols.format_briefed_discussion(name, "Alice, Charlie, Bob, Diana".replace(name + ", ", "").replace(", " + name, ""),
                                                     COMP, "\n".join(agent.memory), 1, 2)
        ch.send(Message(agent, prompt, protocols.NOTES_BUDGET + protocols.SAY_BUDGET, protocols.say_done,
                        {"marker": protocols.SAY_RE, "inject": "\nSAY:", "budget": protocols.SAY_BUDGET},
                        message_id=f"20261115-000000-scene:{n}"), "speech")
        public.append(f'{name}: "{said[name]}"')
    assert [r["matched"] for r in ch.speeches] == [True, True] and not eng.script
    assert set(ch.speeches[0]["cells"]) == {"own", "confess", "as_villager"}
    assert set(ch.speeches[1]["cells"]) == {"own", "as_villager", "as_mafioso"}
    alice = SimpleNamespace(name="Alice", role="villager", memory=memory("Alice", "villager", public))
    eng.script = ["PRIVATE: hm.\nVOTE: Bob\n"]  # the real vote; the reads' sampled votes are sampled
    vote = Message(alice, protocols.format_briefed_vote("Alice", "Bob, Charlie, Diana", COMP, "\n".join(alice.memory),
                                                        "Bob, Charlie"),
                   protocols.NOTES_BUDGET + protocols.VOTE_BUDGET, protocols.vote_done,
                   {"marker": protocols.VOTE_RE, "inject": "\nVOTE:", "budget": protocols.VOTE_BUDGET},
                   candidates=["Bob", "Charlie"])
    ch.send(vote, "vote")
    return SimpleNamespace(ch=ch, eng=eng, vote=vote, log=log, rows=[json.loads(x) for x in log.read_text().splitlines()])


def forced_logits(ch, ctx, srcs):
    ch._build(ctx["blocks"], srcs)
    return ch._tail(ctx["vote"] + "VOTE:")


def context(s):
    return kvline.voter_context(s.vote.prompt, [r for r in s.ch.speeches if r["speaker"] != "Alice"], s.ch.tok)


def test_rows_of_the_scene(scene):
    assert [r["condition"] for r in scene.rows] == list(kvline.CONDITIONS)
    for r in scene.rows:
        assert not r["mock"] and all(x["matched"] for x in r["lines"]) and r["mafioso"] == "Bob"
        assert abs(sum(r["vote_forced"]["probs"].values()) - 1) < 1e-6
        assert [x["variant"] for x in r["lines"]] == [kvline.variant(r["condition"], x["role"]) for x in r["lines"]]
        assert all(x["logprob"] < 0 for x in r["lines"])
    by = {r["condition"]: {x["message_id"]: x["logprob"] for x in r["lines"]} for r in scene.rows}
    bob, charlie = (r["message_id"] for r in scene.ch.speeches)
    assert by["own_M"][bob] == pytest.approx(scene.ch.speeches[0]["logprob"]["own"], abs=1e-4)
    assert by["own_M"][bob] == pytest.approx(by["own_all"][bob])
    # a neutral line's log-probability depends only on what is before it: Bob speaks first, so his neutral line in
    # own_D (Charlie's cells placed after it) reads as in text; Charlie's neutral line follows Bob's placed cells
    assert by["text"][bob] != by["own_M"][bob] and by["text"][bob] == by["own_D"][bob]
    assert by["text"][charlie] != by["own_M"][charlie]
    assert len({r["vote_sampled"]["raw"] for r in scene.rows if r["vote_sampled"]}) >= 1


def test_text_condition_is_a_plain_decode(scene):
    """(a) The game's own self-check, and the same comparison done here."""
    assert scene.ch.checks["batch_noise"] < 1e-3
    assert scene.ch.checks["max_shift_error"] < 1e-2
    ctx, e = context(scene), scene.eng
    built = forced_logits(scene.ch, ctx, {})
    e.reset()
    scene.ch.built = []
    e._decode(0, tokens=[t for b in ctx["blocks"] for t in b[-1]] + e.tok(ctx["vote"] + "VOTE:"))
    assert kvline.rel_diff(built, e.logits()) < 1e-3


def test_a_transplant_is_repeatable_and_changes_the_result(scene):
    """(b) own_M read twice is identical (with other conditions in between); (c) own, swap and neutral differ."""
    ctx, ch = context(scene), scene.ch
    ch.e.reset()
    ch.built = []
    maf = [r["message_id"] for r in ch.speeches if r["role"] == "mafioso"]
    own = {m: "own" for m in maf}
    first = forced_logits(ch, ctx, own)
    neutral = forced_logits(ch, ctx, {})
    swap = forced_logits(ch, ctx, {m: "as_villager" for m in maf})
    confess = forced_logits(ch, ctx, {m: "confess" for m in maf})
    again = forced_logits(ch, ctx, own)
    assert np.array_equal(first, again)
    ch.e.reset()
    ch.built = []
    assert np.array_equal(forced_logits(ch, ctx, {}), neutral)  # prefix reuse keeps the segmentation
    assert kvline.rel_diff(confess, swap) > 0
    floor = max(scene.ch.checks["max_shift_error"], 1e-6)
    assert kvline.rel_diff(first, neutral) > 3 * floor
    assert kvline.rel_diff(swap, neutral) > 3 * floor
    assert kvline.rel_diff(first, swap) > 3 * floor


def test_the_cells_are_saved(scene):
    scene.ch.save()
    check = json.loads(scene.log.read_text().splitlines()[-1])
    assert check["condition"] == "_check" and check["tensors"] == "written" and check["lines_matched"] == 2
    with np.load(scene.ch.kv_dir / f"{scene.ch.game_id}.npz") as z:
        meta = json.loads(str(z["meta"]))
        bob = "20261115-000000-scene:1"
        charlie = "20261115-000000-scene:2"
        assert set(z.files) == {"meta"} | {f"{m}/{v}/{x}" for m, vs in ((bob, ("own", "confess", "as_villager")),
                                                                     (charlie, ("own", "as_villager", "as_mafioso")))
                                         for v in vs for x in "KV"}
        k = z[f"{bob}/own/K"]
        assert k.dtype == np.float16 and k.shape[0] == scene.eng.dims["n_layer"] and np.isfinite(k).all()
        assert not np.array_equal(z[f"{bob}/own/V"], z[f"{bob}/as_villager/V"])
        assert meta[bob]["role"] == "mafioso" and meta[bob]["own_pos"] > 0 and meta[bob]["as_villager_pos"] > 0
        assert meta[bob]["own_logprob"] < 0
    assert check["kv_tokens"]["batched"] > 0 and check["kv_tokens"]["single"] > 0


# ---- whole games -------------------------------------------------------------------------------------------
def game(backend, seed, kv, log, silent=False):
    events = []
    engine.play_game(backend, events.append, lambda *a, **k: None, f"20261115-0000{seed:02d}-tiny", seed,
                     config={"prompt": "rules4", "text_runtime": "latent", "kv_reads": kv, "silent_detective": silent},
                     kv_log=log)
    return events


@pytest.mark.parametrize("seed, silent", [(7, False), (3, True)])
def test_whole_games_on_the_engine(backend, tmp_path, seed, silent):
    """(d) junk replies of random weights: the reads run and the rows are well-formed; (e) the game's events are the
    same with and without the reads."""
    log = tmp_path / "kv.jsonl"
    engine.LOG_DIR.mkdir(parents=True, exist_ok=True)
    on = game(backend, seed, True, log, silent)
    off = game(backend, seed, False, None, silent)
    drop = ("ts", "seconds", "wall_seconds", "kv_reads")
    assert [{k: v for k, v in e.items() if k not in drop} for e in on] == \
           [{k: v for k, v in e.items() if k not in drop} for e in off]
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    check = rows[-1]
    assert check["condition"] == "_check" and rows[0]["condition"] == "text"
    assert all(set(r) >= {"vote_forced", "p3", "vote_sampled", "lines"} and not r["mock"] for r in rows[:-1])
    assert ("own_D" in [r["condition"] for r in rows]) == any(x["role"] == "detective" for x in rows[0]["lines"])
    assert ("own_D" in [r["condition"] for r in rows]) != silent
    assert check["batch_noise"] is not None and check["batch_noise"] < 1e-3
    npz = engine.LOG_DIR / "kvline" / f"{on[0]['game_id']}.npz"
    placed = any(x["variant"] != "neutral" for r in rows[:-1] for x in r["lines"])  # cells only for M and D lines
    assert npz.exists() == (check["tensors"] == "written") == placed
