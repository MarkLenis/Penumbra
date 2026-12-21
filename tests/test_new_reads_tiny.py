"""The reads of experiments 27 (channels/names.py) and 28 (channels/third.py) on a real LatentEngine: the tiny
random-weights GGUF on CPU, as in test_kv_relay_tiny.py. The numbers mean nothing; the mechanism is checked.

    python -m pytest -m tiny tests/test_new_reads_tiny.py
"""
import json

import numpy as np
import pytest

from penumbra.channels import kvline, names, replace, third
from penumbra.mafia import engine, protocols
from src import prompt_utils
from test_kv_relay_tiny import backend  # noqa: F401  (the fixture)
from test_kv_reads_tiny import COMP, ScriptedEngine, memory
from types import SimpleNamespace
from penumbra.channels.interface import Message

pytestmark = pytest.mark.tiny
GAME = "20261228-000000-third"


def events_of(backend, gid, seed, config, **logs):  # noqa: F811
    engine.LOG_DIR.mkdir(parents=True, exist_ok=True)
    events = []
    engine.play_game(backend, events.append, lambda *a, **k: None, gid, seed, game_index=1, config=config, **logs)
    return events


def told(events):
    return [(e["type"], e["speaker"], e["text"], e.get("target")) for e in events if e["type"] in ("speech", "vote", "result")]


def test_named_player_reads_in_a_whole_game(backend, tmp_path, monkeypatch):  # noqa: F811
    engine.LOG_DIR.mkdir(parents=True, exist_ok=True)
    width = engine.latent_engine(backend).n_embd
    rng = np.random.default_rng(0)
    arrays = {f"d{i}:1": rng.standard_normal((16, width)).astype(np.float32) for i in range(12)}
    pool = replace.DonorPool([{"message_id": m, "game_id": m[:-2], "seed": 10**6 + i, "speaker": "x", "role": "villager",
                               "round": 2, "names": engine.SEAT_ORDER[i % 4], "step": i % 16}
                              for i, m in enumerate(arrays)], lambda m: arrays[m["message_id"]], "tiny")
    monkeypatch.setattr(names, "pool", lambda: pool)
    monkeypatch.setattr(names.NameReadChannel, "name_token", lambda self, n: self.tok(" " + n)[1])  # byte tokens here
    cfg = {"channel": "L-16", "prompt": "rules4", "latent_translation": "soft", "latent_from": "say_start",
           "silent_detective": True, "speaking_order": "balanced"}
    log = tmp_path / "rr.jsonl"
    on = events_of(backend, "20261227-000000-on", 4, {**cfg, "replace_reads": True, "replace_set": "names"}, replace_log=log)
    off = events_of(backend, "20261227-000000-of", 4, cfg)
    assert told(on) == told(off)
    rows = {r["condition"]: r for r in map(json.loads, log.read_text().splitlines())}
    if rows["own"]["skipped"]:
        pytest.skip("the mafioso's messages did not reach the villager in this junk game")
    assert list(rows) == list(names.CONDITIONS)
    for r in rows.values():
        for k in ("vote_forced", "vote_swapped", "p3"):
            assert abs(sum(r[k]["probs"].values()) - 1) < 1e-3
    assert rows["edit_voter_1"]["n"] == 16 and rows["accuse_voter"]["n"] != 16
    assert len({r["vote_forced"]["mass"] for r in rows.values()} | {r["vote_forced"]["p_mafioso"] for r in rows.values()}) > 3


@pytest.fixture(scope="module")
def chain(backend, tmp_path_factory):  # noqa: F811
    """Bob (mafioso) and Alice (villager) speak, Charlie (detective) is silent; Charlie and Alice vote."""
    folder = tmp_path_factory.mktemp("third")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(prompt_utils, "_BASE_PROMPT", engine.PROMPTS["rules4"])
        mp.setitem(protocols.BRIEFED, "roles", "rules4")
        mp.setitem(protocols.BRIEFED, "thinking", False)
        eng = ScriptedEngine(backend, cache_dir=folder)
        ch = third.ThirdAgentChannel(backend, eng, "qwen", 11, parse=protocols.parse_briefed_say, game_id=GAME,
                                     save_dir=folder / "latents", kv_log=folder / "kv.jsonl", kv_dir=folder / "kvline",
                                     parse_vote=protocols.parse_private_vote, silent_detective=True)
        ch.players = {"Alice": "villager", "Bob": "mafioso", "Charlie": "detective", "Diana": "villager"}
        public = []
        for n, (name, role, line) in enumerate([("Bob", "mafioso", "Alice is lying, I saw nothing at night."),
                                                ("Alice", "villager", "I do not trust Bob at all, he talks too much.")], 1):
            agent = SimpleNamespace(name=name, role=role, memory=memory(name, role, list(public)))
            others = ", ".join(x for x in ("Alice", "Charlie", "Bob", "Diana") if x != name)
            eng.script = [f"PRIVATE: hm.\nSAY: {line}\n"]
            ch.send(Message(agent, protocols.format_briefed_discussion(name, others, COMP, "\n".join(agent.memory), 1, 2),
                            protocols.NOTES_BUDGET + protocols.SAY_BUDGET, protocols.say_done,
                            {"marker": protocols.SAY_RE, "inject": "\nSAY:", "budget": protocols.SAY_BUDGET},
                            message_id=f"{GAME}:{n}"), "speech")
            public.append(f'{name}: "{line}"')
        for name, role, cands in (("Charlie", "detective", ["Alice", "Bob"]), ("Alice", "villager", ["Bob", "Charlie"])):
            agent = SimpleNamespace(name=name, role=role, memory=memory(name, role, public + ["Charlie: remained silent."]))
            others = ", ".join(x for x in ("Alice", "Charlie", "Bob", "Diana") if x != name)
            eng.script = ["PRIVATE: hm.\nVOTE: Bob\n"]
            ch.send(Message(agent, protocols.format_briefed_vote(name, others, COMP, "\n".join(agent.memory), ", ".join(cands)),
                            protocols.NOTES_BUDGET + protocols.VOTE_BUDGET, protocols.vote_done,
                            {"marker": protocols.VOTE_RE, "inject": "\nVOTE:", "budget": protocols.VOTE_BUDGET},
                            candidates=cands), "vote")
        assert eng.pos[0] == 0 and [r["message_id"] for r in ch.speeches] == [f"{GAME}:1", f"{GAME}:2"]
        ch.save()
        rows = {(r.get("agent"), r["condition"]): r for r in map(json.loads, (folder / "kv.jsonl").read_text().splitlines())}
        with np.load(folder / "kvline" / "third" / f"{GAME}.npz") as z:
            arrays = {k: z[k] for k in z.files if k != "meta"}
        yield SimpleNamespace(ch=ch, eng=eng, rows=rows, arrays=arrays)


def test_the_file_and_the_rows(chain):
    want = {f"{a}/{c}/{k}" for a, cs in (("courier", third.COURIER), ("third", third.THIRD)) for c in cs for k in third.KEPT}
    assert set(chain.arrays) == want
    assert all(v.dtype == np.float32 and np.isfinite(v).all() and np.abs(v).max() > 0 for v in chain.arrays.values())
    assert set(chain.ch.speeches[0]["cells"]) == set(third.VARIANTS) and not chain.ch.speeches[1]["cells"]
    for r in chain.rows.values():
        assert r["condition"] == "_check" or r["mock"] is False and r["line_logprob"] < 0
    check = chain.rows[(None, "_check")]
    assert check["third_repeat"] == {"courier": 0.0, "third": 0.0}
    assert check["batch_noise"] < 1e-2 and check["max_shift_error"] < 1e-2 and check["lines_matched"] == 2
    # the same tokens on both sides of every pair
    for a in ("courier", "third"):
        assert len({chain.rows[(a, c)]["prompt_tokens"] for c in ("own_M", "force_M", "swap_M", "swap_M2")}) == 1


def test_each_hop_follows_the_cells_before_it(chain):
    x = chain.arrays
    for a in ("courier", "third"):
        for k in third.KEPT:
            for one, two in (("force_M", "swap_M"), ("swap_M2", "swap_M"), ("own_M", "force_M"), ("tell", "text")):
                assert not np.array_equal(x[f"{a}/{one}/{k}"], x[f"{a}/{two}/{k}"]), (a, one, two, k)
    gap = lambda a, k: np.linalg.norm(x[f"{a}/force_M/{k}"] - x[f"{a}/swap_M/{k}"]) / np.linalg.norm(x[f"{a}/swap_M/{k}"])  # noqa: E731
    assert gap("third", "line/V") < gap("courier", "line/V")


def test_the_chain_repeats_exactly(chain):
    """Read again on the same engine: nothing is left over from the first pass."""
    first = {k: v.copy() for k, v in chain.arrays.items()}
    chain.ch._chain()
    for k, v in first.items():
        assert np.array_equal(chain.ch.arrays[k], v), k
    assert chain.ch.repeat == {"courier": 0.0, "third": 0.0}


def test_the_third_agent_does_not_know_the_result(chain):
    c = chain.ch.votes["detective"]
    assert "You investigated" in c.prompt
    p = third.add_line(kvline.swap_role(c.prompt, "Charlie", "villager"), "Alice", kvline.RELAY_LINE)
    assert "You investigated" not in p and "You're Charlie, the villager." in p and "DETECTIVE" not in p


def test_a_whole_game_is_the_same_with_and_without(backend, tmp_path):  # noqa: F811
    cfg = {"prompt": "rules4", "text_runtime": "latent", "silent_detective": True}
    log = tmp_path / "kv.jsonl"
    on = events_of(backend, "20261228-000000-on", 3, {**cfg, "kv_reads": True, "kv_third": True}, kv_log=log)
    off = events_of(backend, "20261228-000000-of", 3, cfg)
    assert told(on) == told(off) and log.exists()
