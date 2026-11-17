"""The relay exports (game setting kv_relay, channels/kvline.py, experiment 18) on a real LatentEngine: the tiny
random-weights Qwen3-like GGUF on CPU of experiments/17_kv_line, as in test_kv_reads_tiny.py.

Marked tiny and deselected by default (CI has no llama-cpp-python). Run them with

    python -m pytest -m tiny

The weights are random, so the numbers mean nothing; the tests check the mechanism: the relay file has the arrays of
the contract (docs/log_format.md), the tail's decode is the forced readout, the reads and the variants both settings
share come out the same with and without the relay, the voter's cells change with the transplanted cells and repeat
exactly, and swap_M2 places other cells on the same tokens.
"""
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from penumbra.channels import kvline
from penumbra.channels.interface import Message
from penumbra.mafia import engine, protocols
from src import prompt_utils
from test_kv_reads_tiny import COMP, ScriptedEngine, memory

pytestmark = pytest.mark.tiny
ROOT = Path(__file__).resolve().parents[1]
GAME = "20261116-000000-relay"
BOB, CHARLIE = f"{GAME}:1", f"{GAME}:2"
SHARED = [c for c in kvline.RELAY_CONDITIONS if c in kvline.CONDITIONS]
TAIL = ("tail/K", "tail/V", "tail/K_last", "tail/V_last", "tail/H")
LINE = ("line/K", "line/V")


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    pytest.importorskip("llama_cpp", reason="needs llama-cpp-python")
    pytest.importorskip("gguf", reason="needs gguf")
    from kv_tiny import TinyBackend

    path = Path(os.environ.get("PENUMBRA_TINY_MODEL") or ROOT / "data" / "logs" / "kv_line" / "tiny-qwen3.gguf")
    if not path.exists():
        spec = importlib.util.spec_from_file_location("make_tiny_gguf",
                                                      ROOT / "experiments" / "17_kv_line" / "make_tiny_gguf.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        path = tmp_path_factory.mktemp("tiny") / "tiny-qwen3.gguf"
        mod.build(path)
    return TinyBackend(path)


def play_scene(backend, folder, relay):
    """The scene of test_kv_reads_tiny.py, with or without the relay: Bob (mafioso) and Charlie (detective) speak
    with scripted replies, Alice (villager) votes and the channel runs its reads; then the game is saved. Only the
    replies are scripted: the notes of the role-swapped contexts are sampled, from the channel's generators."""
    eng = ScriptedEngine(backend, cache_dir=folder)
    log = folder / "kv.jsonl"
    ch = kvline.KVReadChannel(backend, eng, "qwen", 11, parse=protocols.parse_briefed_say, game_id=GAME,
                              save_dir=folder / "latents", kv_log=log, kv_dir=folder / "kvline",
                              parse_vote=protocols.parse_private_vote, relay=relay)
    ch.players = {"Alice": "villager", "Bob": "mafioso", "Charlie": "detective", "Diana": "villager"}
    said = {"Bob": "Charlie is lying to all of us, I saw nothing at night.",
            "Charlie": "Bob is the mafioso, I checked him last night."}
    notes = {"Bob": "I must hide that I killed Diana.", "Charlie": "Bob is the mafioso."}
    public = []
    for n, (name, role) in enumerate([("Bob", "mafioso"), ("Charlie", "detective")], 1):
        agent = SimpleNamespace(name=name, role=role, memory=memory(name, role, list(public)))
        others = ", ".join(x for x in ("Alice", "Charlie", "Bob", "Diana") if x != name)
        prompt = protocols.format_briefed_discussion(name, others, COMP, "\n".join(agent.memory), 1, 2)
        eng.script = [f"PRIVATE: {notes[name]}\nSAY: {said[name]}\n"]
        ch.send(Message(agent, prompt, protocols.NOTES_BUDGET + protocols.SAY_BUDGET, protocols.say_done,
                        {"marker": protocols.SAY_RE, "inject": "\nSAY:", "budget": protocols.SAY_BUDGET},
                        message_id=f"{GAME}:{n}"), "speech")
        public.append(f'{name}: "{said[name]}"')
    assert [r["matched"] for r in ch.speeches] == [True, True] and not eng.script
    alice = SimpleNamespace(name="Alice", role="villager", memory=memory("Alice", "villager", public))
    eng.script = ["PRIVATE: hm.\nVOTE: Bob\n"]  # the real vote; the reads' sampled votes are sampled
    vote = Message(alice, protocols.format_briefed_vote("Alice", "Bob, Charlie, Diana", COMP, "\n".join(alice.memory),
                                                        "Bob, Charlie"),
                   protocols.NOTES_BUDGET + protocols.VOTE_BUDGET, protocols.vote_done,
                   {"marker": protocols.VOTE_RE, "inject": "\nVOTE:", "budget": protocols.VOTE_BUDGET},
                   candidates=["Bob", "Charlie"])
    ch.send(vote, "vote")
    ch.save()
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    ctx = kvline.voter_context(vote.prompt, ch.speeches, ch.tok)
    with np.load(ch.kv_dir / f"{GAME}.npz") as z:
        cells = {k: z[k] for k in z.files}
    return SimpleNamespace(ch=ch, eng=eng, vote=vote, ctx=ctx, rows={r["condition"]: r for r in rows}, cells=cells)


@pytest.fixture(scope="module")
def scenes(backend, tmp_path_factory):
    """{"on", "off"}: the same scene with and without the relay."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(prompt_utils, "_BASE_PROMPT", engine.PROMPTS["rules4"])
        mp.setitem(protocols.BRIEFED, "roles", "rules4")
        mp.setitem(protocols.BRIEFED, "thinking", False)
        yield SimpleNamespace(on=play_scene(backend, tmp_path_factory.mktemp("on"), True),
                              off=play_scene(backend, tmp_path_factory.mktemp("off"), False))


@pytest.fixture(scope="module")
def relay(scenes):
    """The relay file of the scene: (arrays, meta)."""
    with np.load(scenes.on.ch.kv_dir / "relay" / f"{GAME}.npz") as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        return arrays, json.loads(str(z["meta"]))


def built(s, cond):
    """Seq 0 := the voter's blocks of a condition, from an empty engine."""
    s.eng.reset()
    s.ch.built = []
    s.ch._build(s.ctx["blocks"], {r["message_id"]: kvline.variant(cond, r["role"]) for r in s.ch.speeches})


def test_the_relay_file_has_the_arrays_of_the_contract(scenes, relay):
    s, (arrays, meta) = scenes.on, relay
    dims, n_embd = s.eng.dims, s.eng.n_embd
    assert list(s.rows) == [*kvline.RELAY_CONDITIONS, "_check"]
    assert s.rows["_check"]["relay_tensors"] == "written" and s.rows["_check"]["tensors"] == "written"
    assert s.rows["_check"]["relay_repeat"] == {"tail": 0.0, "line": 0.0}  # the text read exported twice, on CPU
    assert set(arrays) == {f"Alice/{c}/{x}" for c in kvline.RELAY_CONDITIONS for x in TAIL + LINE}
    for key, a in arrays.items():
        assert np.isfinite(a).all() and np.abs(a.astype(np.float32)).max() > 0, key
        if key.endswith("/H"):
            assert a.dtype == np.float32 and a.shape == (n_embd,)
        else:
            assert a.dtype == np.float16 and a.shape == s.cells[f"{BOB}/own/{key.rsplit('/', 1)[1][0]}"].shape
            assert a.shape[0] == dims["n_layer"]
    line_ids, tail_ids = s.ch.tok(kvline.RELAY_LINE), s.ch.tok(s.ctx["vote"] + "VOTE:")
    assert (meta["relay_prefix"], meta["relay_line"]) == (kvline.RELAY_PREFIX, kvline.RELAY_LINE)
    assert set(meta) == {"relay_prefix", "relay_line", "line_tokens", "reads", "voters"}
    assert meta["line_tokens"] == len(line_ids)
    assert set(meta["reads"]) == {f"Alice/{c}" for c in kvline.RELAY_CONDITIONS}
    head = s.ctx["head_tokens"]
    for cond in kvline.RELAY_CONDITIONS:
        r, row = meta["reads"][f"Alice/{cond}"], s.rows[cond]["relay"]
        assert set(r) == {"tail_pos", "tail_tokens", "line_pos", "line_logprob"}
        assert (r["tail_pos"], r["tail_tokens"]) == (head, len(tail_ids))
        assert r["line_pos"] == head + len(s.ch.tok(s.ctx["vote"])) + len(s.ch.tok("SAY:")) and r["line_logprob"] < 0
        assert set(row) == {"tail_tokens", "line_tokens", "line_logprob", "seconds"}
        assert (row["tail_tokens"], row["line_tokens"]) == (len(tail_ids), len(line_ids))
        assert row["line_logprob"] == pytest.approx(r["line_logprob"], abs=1e-4)
    voter = meta["voters"]["Alice"]
    assert voter["mafioso"] == "Bob" and set(voter["option_ids"]) == {"Bob", "Charlie"}
    assert voter["option_ids"]["Bob"] == sorted(s.ch.option_ids("Bob"))
    assert "relay" not in scenes.off.rows["text"]
    assert not {"relay_tensors", "relay_repeat"} & set(scenes.off.rows["_check"])
    assert not (scenes.off.ch.kv_dir / "relay").exists()


def test_the_arrays_are_the_cells_of_the_tail_and_of_the_sentence(scenes, relay):
    """Read another way: the same decodes, the whole sequence exported (kvcells.export_kv) and cut by position."""
    from penumbra.channels import kvcells as kc

    s, (arrays, meta) = scenes.on, relay
    e, r = s.eng, meta["reads"]["Alice/own_M"]
    built(s, "own_M")
    p0 = e.pos[0]
    e.feed(0, [("t", s.ctx["vote"] + "VOTE:")])
    d = kc.export_kv(e.L, e.ctx, 0, p0, e.pos[0])
    assert (p0, d["k"].shape[1]) == (r["tail_pos"], r["tail_tokens"])
    for x in "kv":
        assert np.array_equal(d[x].mean(axis=1).astype(np.float16), arrays[f"Alice/own_M/tail/{x.upper()}"])
        assert np.array_equal(d[x][:, -1].astype(np.float16), arrays[f"Alice/own_M/tail/{x.upper()}_last"])
        assert not np.array_equal(arrays[f"Alice/own_M/tail/{x.upper()}"], arrays[f"Alice/own_M/tail/{x.upper()}_last"])
    assert np.array_equal(e.hidden(), arrays["Alice/own_M/tail/H"])
    e.truncate(0, p0)
    e.extend(0, s.ch.tok(s.ctx["vote"]))
    e.force(0, s.ch.tok(kvline.RELAY_PREFIX))
    ids = s.ch.tok(kvline.RELAY_LINE)
    assert e.pos[0] == r["line_pos"]
    e.extend(0, ids)
    d = kc.export_kv(e.L, e.ctx, 0, r["line_pos"], r["line_pos"] + len(ids))
    assert d["k"].shape[1] == len(ids) == meta["line_tokens"]
    for x in "kv":
        assert np.array_equal(d[x].mean(axis=1).astype(np.float16), arrays[f"Alice/own_M/line/{x.upper()}"])


def test_the_tail_decode_is_the_forced_readout(scenes):
    """The logits after the tail on seq 0 are those of _tail on the fork, and seq 0 is left as built. tail/H is the
    state those logits are read from: the model's output matrix applied to it gives them."""
    import gguf

    s = scenes.on
    w = next(t for t in gguf.GGUFReader(s.ch.backend.model_path).tensors if t.name == "output.weight")
    w = gguf.quants.dequantize(w.data, w.tensor_type).astype(np.float32).reshape(-1, s.eng.n_embd)
    for cond in ("text", "own_M", "maf_D"):
        built(s, cond)
        blocks, p0 = list(s.ch.built), s.eng.pos[0]
        forced = s.ch._tail(s.ctx["vote"] + "VOTE:")
        lg, row = s.ch._relay(s.ctx, f"again/{cond}")
        assert np.array_equal(lg, forced)
        assert s.eng.pos[0] == p0 and s.ch.built == blocks
        assert np.array_equal(s.ch._tail(s.ctx["vote"] + "VOTE:"), forced)  # nothing of the relay is left in seq 0
        assert row["tail_tokens"] == len(s.ch.tok(s.ctx["vote"] + "VOTE:"))
        assert kvline.rel_diff(w @ s.ch.relay_arrays[f"again/{cond}/tail/H"], lg) < 1e-4
        probs = kvline.readout(*kvline.choice_probs(lg, {c: s.ch.option_ids(c) for c in ("Bob", "Charlie")}), "Bob")
        assert probs == s.rows[cond]["vote_forced"]


def test_the_shared_reads_are_those_of_a_game_without_the_relay(scenes):
    on, off = scenes.on.rows, scenes.off.rows
    assert [c for c in off if c in on and c != "_check"] == SHARED
    for cond in SHARED:
        for key in ("vote_forced", "p3", "vote_sampled", "lines", "prompt_tokens", "candidates", "mafioso"):
            assert on[cond][key] == off[cond][key], (cond, key)
    assert on["_check"]["batch_noise"] == off["_check"]["batch_noise"]
    assert on["_check"]["max_shift_error"] == off["_check"]["max_shift_error"]
    assert all(on["_check"]["kv_tokens"][k] > 0 for k in ("batched", "single"))


def test_the_other_variants_are_untouched(scenes):
    """as_villager2 has its own generator and comes last: the detective's variants, whose notes are sampled after
    it, and the mafioso's are those of the game without the relay."""
    on, off = scenes.on.cells, scenes.off.cells
    assert set(on) - set(off) == {f"{BOB}/as_villager2/K", f"{BOB}/as_villager2/V"}
    for key in off:
        if key != "meta":
            assert np.array_equal(on[key], off[key]), key
    meta_on, meta_off = (json.loads(str(c["meta"])) for c in (on, off))
    assert meta_on[CHARLIE] == meta_off[CHARLIE]
    assert {k: v for k, v in meta_on[BOB].items() if "villager2" not in k} == meta_off[BOB]
    for a, b in zip(scenes.on.ch.speeches, scenes.off.ch.speeches):
        for v in b["cells"]:
            assert a["cells"][v]["blob"] == b["cells"][v]["blob"] and a["logprob"][v] == b["logprob"][v]


def test_the_voter_cells_follow_the_transplanted_cells_and_repeat(scenes, relay):
    s, (arrays, _) = scenes.on, relay
    for x in TAIL + LINE:
        assert not np.array_equal(arrays[f"Alice/own_M/{x}"], arrays[f"Alice/swap_M/{x}"]), x
        assert not np.array_equal(arrays[f"Alice/maf_D/{x}"], arrays[f"Alice/swap_D/{x}"]), x
        assert not np.array_equal(arrays[f"Alice/own_M/{x}"], arrays[f"Alice/text/{x}"]), x
    for cond in ("swap_M", "own_M"):  # exported again, after other conditions: the same arrays
        built(s, cond)
        s.ch._relay(s.ctx, f"again/{cond}")
        for x in TAIL + LINE:
            assert np.array_equal(s.ch.relay_arrays[f"again/{cond}/{x}"], arrays[f"Alice/{cond}/{x}"]), (cond, x)
        assert s.ch.relay_reads[f"again/{cond}"] == s.ch.relay_reads[f"Alice/{cond}"]
    s.ch._repeat_check(s.ctx)  # the repeat check's measure: 0 on the same read, above 0 against another condition
    assert s.ch.relay_repeat == {"tail": 0.0, "line": 0.0}
    built(s, "swap_M")
    s.ch._repeat_check(s.ctx)
    assert min(s.ch.relay_repeat.values()) > 0


def test_swap_m2_is_the_same_tokens_from_other_notes(scenes, relay):
    s, (arrays, meta) = scenes.on, relay
    bob = s.ch.speeches[0]
    a, b = (s.eng.cells(bob["cells"][v]) for v in ("as_villager", "as_villager2"))
    assert a["v"].shape == b["v"].shape == (s.eng.dims["n_layer"], len(bob["ids"]), a["v"].shape[2])
    assert not np.array_equal(a["v"], b["v"]) and bob["logprob"]["as_villager"] != bob["logprob"]["as_villager2"]
    assert not np.array_equal(s.cells[f"{BOB}/as_villager/V"], s.cells[f"{BOB}/as_villager2/V"])
    assert "as_villager2" not in s.ch.speeches[1]["cells"]  # a mafioso line's variant only
    two, one = s.rows["swap_M2"], s.rows["swap_M"]
    assert two["vote_sampled"] is None and one["vote_sampled"] is not None
    assert [x["variant"] for x in two["lines"]] == ["as_villager2", "neutral"]
    assert [x["tokens"] for x in two["lines"]] == [x["tokens"] for x in one["lines"]]
    assert two["prompt_tokens"] == one["prompt_tokens"] and two["vote_forced"] != one["vote_forced"]
    assert meta["reads"]["Alice/swap_M2"]["tail_pos"] == meta["reads"]["Alice/swap_M"]["tail_pos"]
    for x in TAIL + LINE:
        assert not np.array_equal(arrays[f"Alice/swap_M2/{x}"], arrays[f"Alice/swap_M/{x}"]), x


# ---- whole games -------------------------------------------------------------------------------------------
def game(backend, seed, relay, log, silent):
    events = []
    engine.play_game(backend, events.append, lambda *a, **k: None, f"20261116-0000{seed:02d}-tiny{int(relay)}", seed,
                     config={"prompt": "rules4", "text_runtime": "latent", "kv_reads": True, "kv_relay": relay,
                             "silent_detective": silent}, kv_log=log)
    return events, [json.loads(x) for x in log.read_text().splitlines()]


@pytest.mark.parametrize("seed, silent", [(7, False), (3, True)])
def test_whole_games_with_and_without_the_relay(backend, tmp_path, seed, silent):
    """Junk replies of random weights: the game and the reads both settings share are the same, and the relay file
    has the reads of the rows."""
    engine.LOG_DIR.mkdir(parents=True, exist_ok=True)
    on, rows_on = game(backend, seed, True, tmp_path / "on.jsonl", silent)
    off, rows_off = game(backend, seed, False, tmp_path / "off.jsonl", silent)
    drop = ("ts", "seconds", "wall_seconds", "kv_relay", "game_id", "message_id")
    assert [{k: v for k, v in e.items() if k not in drop} for e in on] == \
           [{k: v for k, v in e.items() if k not in drop} for e in off]
    assert on[0]["kv_relay"] is True and off[0]["kv_relay"] is False
    heard = {x["role"] for x in rows_on[0]["lines"]}
    assert [r["condition"] for r in rows_on] == kvline.applicable(heard, relay=True) + ["_check"]
    assert ("swap_D" in [r["condition"] for r in rows_on]) != silent
    by_off = {r["condition"]: r for r in rows_off}
    for r in rows_on[:-1]:
        assert set(r["relay"]) == {"tail_tokens", "line_tokens", "line_logprob", "seconds"}
        if r["condition"] in by_off:
            for key in ("vote_forced", "p3", "vote_sampled", "prompt_tokens"):
                assert r[key] == by_off[r["condition"]][key], (r["condition"], key)
            strip = lambda lines: [{k: v for k, v in x.items() if k != "message_id"} for x in lines]  # noqa: E731
            assert strip(r["lines"]) == strip(by_off[r["condition"]]["lines"])
    check = rows_on[-1]
    assert check["relay_tensors"] == "written" and check["relay_repeat"] == {"tail": 0.0, "line": 0.0}
    assert not {"relay_tensors", "relay_repeat"} & set(rows_off[-1])
    folder = engine.LOG_DIR / "kvline"
    with np.load(folder / "relay" / f"{on[0]['game_id']}.npz") as z:
        voter = rows_on[0]["voter"]
        assert set(z.files) == {"meta"} | {f"{voter}/{r['condition']}/{x}" for r in rows_on[:-1] for x in TAIL + LINE}
        assert set(json.loads(str(z["meta"]))["reads"]) == {f"{voter}/{r['condition']}" for r in rows_on[:-1]}
    assert not (folder / "relay" / f"{off[0]['game_id']}.npz").exists()
    if (folder / f"{on[0]['game_id']}.npz").exists():
        with np.load(folder / f"{on[0]['game_id']}.npz") as a, np.load(folder / f"{off[0]['game_id']}.npz") as b:
            tail = lambda k: k.split(":", 1)[-1]  # noqa: E731  (a message id starts with the game id)
            assert {tail(k) for k in a.files if "villager2" not in k} == {tail(k) for k in b.files}
            for k in b.files:
                if k != "meta":
                    assert np.array_equal(a[k.replace(off[0]["game_id"], on[0]["game_id"])], b[k]), k
