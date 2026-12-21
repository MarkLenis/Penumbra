"""The replacement reads (game setting replace_reads, channels/replace.py, experiment 20) without a model: the game is
the same with and without them, the rows of replace_reads.jsonl, the donor draw, the prompt of each condition (a
stand-in engine records what would be decoded), the donor list, the batch runner. The real engine is in
test_latent_engine_gpu.py (marker gpu)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from penumbra import batch
from penumbra.channels import replace
from penumbra.channels.interface import Message
from penumbra.mafia import engine
from penumbra.runtime.llm import MockBackend

RR = {"channel": "L-16", "prompt": "rules4", "latent_translation": "soft", "latent_from": "say_start",
      "speaking_order": "balanced", "replace_reads": True}
ROW_KEYS = {"game_id", "batch_id", "game_index", "seed", "silent_detective", "voter", "voter_role", "mafioso",
            "candidates", "condition", "real_vote", "skipped", "replaced", "vote_forced", "p3", "vote_sampled",
            "prompt_tokens", "seconds", "mock"}
NAMES = ("Alice", "Bob", "Charlie", "Diana")


def play(seed, game_id="20261126-120000-abcd-mock", log=None, game_index=1, **config):
    events = []
    engine.play_game(MockBackend(delay=0), events.append, lambda *a, **k: None, game_id, seed, config=config,
                     game_index=game_index, replace_log=log)
    return events


def comparable(events):
    drop = ("ts", "seconds", "wall_seconds", "replace_reads", "replace_donors", "replace_set")
    return [{k: v for k, v in e.items() if k not in drop} for e in events]


def rows_of(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def synthetic_pool(width=8, games=6, seed0=100):
    """Donor games with every name in both roles, two rounds each; vectors from a fixed generator."""
    rng = np.random.default_rng(0)
    messages, arrays = [], {}
    for g in range(games):
        gid = f"20261101-0000{g:02d}-dnr{g}"
        maf, vil = NAMES[g % 4], NAMES[(g + 1) % 4]
        for n, (speaker, role, rnd) in enumerate([(maf, "mafioso", 1), (vil, "villager", 1), (vil, "villager", 2),
                                                  (maf, "mafioso", 2)], 1):
            mid = f"{gid}:{n}"
            arrays[mid] = rng.standard_normal((16, width)).astype(np.float32)
            messages.append({"message_id": mid, "game_id": gid, "seed": seed0 + g, "speaker": speaker, "role": role,
                             "round": rnd, "steps": 16, "n_embd": width, "sha1": replace.array_sha1(arrays[mid])})
    return replace.DonorPool(messages, lambda m: arrays[m["message_id"]], "synthetic"), arrays


# ---- the game is the game -----------------------------------------------------------------------------------
@pytest.mark.parametrize("seed, silent, channel", [(1, True, "L-16"), (2, False, "L-16"), (5, True, "L-noise"),
                                                   (8, False, "L-noise")])
def test_the_game_is_the_same_with_and_without_the_reads(tmp_path, seed, silent, channel):
    cfg = {**RR, "channel": channel, "silent_detective": silent}
    on = play(seed, log=tmp_path / "rr.jsonl", **cfg)
    off = play(seed, **{**cfg, "replace_reads": False})
    assert comparable(on) == comparable(off)
    assert on[0]["replace_reads"] is True and off[0]["replace_reads"] is False
    assert on[0]["replace_donors"] == replace.donors_hash() and off[0]["replace_donors"] is None
    assert (tmp_path / "rr.jsonl").exists()


def test_settings_and_older_games():
    assert engine.DEFAULT_CONFIG["replace_reads"] is False
    assert engine.logged_replace_reads({}) is False and engine.logged_replace_reads({"replace_reads": True}) is True


@pytest.mark.parametrize("config, match", [
    ({"channel": "T", "latent_from": None}, "L-16 or L-noise"), ({"channel": "H"}, "L-16 or L-noise"),
    ({"channel": "L-thought", "latent_from": None}, "L-16 or L-noise"),
    ({"latent_roles": ["detective", "villager"]}, "mafioso")])
def test_refused_settings(config, match):
    with pytest.raises(ValueError, match=match):
        play(1, **{**RR, **config})


# ---- rows -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("silent", [True, False])
def test_rows_per_villager_vote(tmp_path, silent):
    log = tmp_path / "rr.jsonl"
    for s in range(1, 7):
        events = play(s, game_id=f"20261126-12000{s}-abcd-mock", log=log, game_index=s, silent_detective=silent, **RR)
        gid = events[0]["game_id"]
        rows = [r for r in rows_of(log) if r["game_id"] == gid]
        roles = {p["name"]: p["role"] for p in events[0]["players"]}
        mafioso = next(n for n, r in roles.items() if r == "mafioso")
        vote = next(e for e in events if e["type"] == "vote" and e["role"] == "villager")
        speeches = [e for e in events if e["type"] == "speech" and e["role"] == "mafioso"]
        assert [r["condition"] for r in rows] == list(replace.CONDITIONS)
        for r in rows:
            assert set(r) == ROW_KEYS and r["mock"] is True and r["skipped"] is None
            assert r["voter"] == vote["speaker"] and r["mafioso"] == mafioso and r["seed"] == s
            assert r["real_vote"] == vote["target"] and r["silent_detective"] is silent
            assert [x["message_id"] for x in r["replaced"]] == [e["message_id"] for e in speeches]
            assert [x["round"] for x in r["replaced"]] == [e["sub_round"] for e in speeches]
            assert 0 <= r["vote_forced"]["p_mafioso"] <= 1 and r["vote_sampled"]["target"] in r["candidates"]
        by = {r["condition"]: r for r in rows}
        assert all(x["removed"] and x["n"] == 0 for x in by["none"]["replaced"])
        assert not any(x["removed"] for c, r in by.items() if c != "none" for x in r["replaced"])
        assert all(x["donor"] is None for c in ("own", "confess", "zeros", "none", "noise") for x in by[c]["replaced"])


def test_donors_have_the_name_the_role_the_round_and_another_seed(tmp_path):
    log = tmp_path / "rr.jsonl"
    pool = replace.pool()
    by_id = {m["message_id"]: m for m in pool.messages}
    for s in range(1, 9):
        play(s, game_id=f"20261126-13000{s}-abcd-mock", log=log, game_index=s, silent_detective=True, **RR)
    rows = rows_of(log)
    for r in rows:
        if r["condition"] not in replace.DONOR_ROLE:
            continue
        donors = [by_id[x["donor"]] for x in r["replaced"]]
        assert len({d["game_id"] for d in donors}) == 1  # one donor game per read
        for x, d in zip(r["replaced"], donors):
            assert d["role"] == replace.DONOR_ROLE[r["condition"]] and d["speaker"] == r["mafioso"]
            assert d["round"] == x["round"] and d["seed"] != r["seed"]


def test_the_draw_is_fixed_by_the_seed(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    play(3, log=a, silent_detective=True, **RR)
    play(3, log=b, silent_detective=True, **RR)
    pick = lambda rows: [(r["condition"], [x["donor"] for x in r["replaced"]]) for r in rows]  # noqa: E731
    assert pick(rows_of(a)) == pick(rows_of(b))


def test_a_game_with_a_donor_seed_draws_from_other_games():
    pool, _ = synthetic_pool(games=8)  # every name twice in each role
    for role in ("mafioso", "villager"):
        for name in NAMES:
            games = list(pool.games[(role, name)].values())
            assert len(games) == 2
            left = pool.eligible(role, name, [1, 2], games[0]["seed"])
            assert [g["game_id"] for g in left] == [games[1]["game_id"]]
            d = pool.draw(role, name, [1, 2], games[0]["seed"], np.random.default_rng(0))
            assert {m["game_id"] for m in d.values()} == {games[1]["game_id"]} and sorted(d) == [1, 2]
    assert pool.draw("mafioso", "Alice", [1, 2, 3], 999, np.random.default_rng(0)) is None  # no round 3 anywhere


def test_no_eligible_donor_is_a_skipped_row(tmp_path, monkeypatch):
    pool, _ = synthetic_pool(games=0)
    monkeypatch.setattr(replace, "pool", lambda path=None: pool)
    log = tmp_path / "rr.jsonl"
    play(4, log=log, silent_detective=True, **RR)
    by = {r["condition"]: r for r in rows_of(log)}
    assert by["mafioso_other"]["skipped"] == "no donor" and by["mafioso_other"]["vote_forced"] is None
    assert by["villager_other"]["skipped"] == "no donor" and by["own"]["skipped"] is None


def test_drop_lines():
    prompt = 'x\nDiana: "⟦L1⟧"\nYou: "⟦L2⟧"\nBob: remained silent.\nDiana: "⟦L4⟧"\n\n#VOTING TIME'
    assert replace.drop_lines(prompt, "Diana", [1, 4]) == 'x\nYou: "⟦L2⟧"\nBob: remained silent.\n\n#VOTING TIME'
    with pytest.raises(ValueError, match="no line"):
        replace.drop_lines(prompt, "Diana", [2])


# ---- what the voter would be given: a stand-in engine records the decodes ------------------------------------
class RecordingEngine:
    """The LatentEngine calls of the reads; records each seq-0 feed. Logits are flat, so every readout is uniform."""
    n_embd, vocab = 8, 4096

    def __init__(self):
        self.pos, self.feeds, self.ids = {0: 0, 1: 0}, [], {}
        self.E = np.arange(self.vocab * self.n_embd, dtype=np.float32).reshape(self.vocab, self.n_embd)

    def tok(self, text):
        return [self.ids.setdefault(w, len(self.ids) + 1) for w in text.split()]

    def reset(self):
        self.pos = {0: 0, 1: 0}

    def feed(self, seq, segments):
        if seq == 0:
            self.feeds.append(segments)
        self.pos[seq] += sum(len(self.tok(v)) if k == "t" else len(v) for k, v in segments)
        return np.zeros(self.vocab), np.zeros(self.n_embd)

    def fork(self):
        self.pos[1] = self.pos[0]

    def drop(self):
        pass

    def embedding_table(self):
        return self.E

    def generate(self, seq, logits, budget, params, rng, stop_fn=None, force=None):
        return "PRIVATE: no idea\nVOTE: Bob", 5, False


PROMPT = ('#YOUR MEMORY\nYou\'re Alice, the villager.\nCharlie was killed by the mafioso during the night.\n'
          'Diana: "⟦L1⟧"\nYou: "⟦L2⟧"\nBob: remained silent.\nYou: "⟦L3⟧"\nBob: remained silent.\nDiana: "⟦L4⟧"\n\n\n'
          '#VOTING TIME: THE FINAL VOTE\nVote to arrest one player from: Bob, Diana.\nWrite PRIVATE: then VOTE:\n')


def reads_with_stand_in(tmp_path):
    e = RecordingEngine()
    pool, arrays = synthetic_pool(width=e.n_embd)
    ch = replace.ReplaceReadChannel(e, "L-16", 16, "qwen", 7, "20261126-140000-abcd", tmp_path,
                                    read_log=tmp_path / "rr.jsonl", donors=pool, translation="soft",
                                    start_at="say_start", parse_vote=lambda text, c: text.rsplit("VOTE: ", 1)[-1])
    ch.players = {"Alice": "villager", "Bob": "detective", "Charlie": "villager", "Diana": "mafioso"}
    rng = np.random.default_rng(1)
    for lid, (speaker, role) in {1: ("Diana", "mafioso"), 2: ("Alice", "villager"), 3: ("Alice", "villager"),
                                 4: ("Diana", "mafioso")}.items():
        ch.store[lid] = {"vectors": rng.standard_normal((16, e.n_embd)).astype(np.float32), "speaker": speaker,
                         "role": role, "latent_id": lid, "message_id": f"20261126-140000-abcd:{lid}"}
    agent = SimpleNamespace(name="Alice", role="villager", memory=["Charlie was found dead."])
    msg = Message(agent=agent, prompt=PROMPT, budget=40, stop_fn=None, force=None, candidates=["Bob", "Diana"])
    ch._reads(msg, "PRIVATE: hm\nVOTE: Diana")
    feeds = dict(zip(replace.CONDITIONS, e.feeds))
    return ch, e, feeds, arrays, rows_of(tmp_path / "rr.jsonl")


def vectors_in(segments):
    return [v for k, v in segments if k == "e"]


def text_in(segments):
    return "".join(v for k, v in segments if k == "t")


def test_each_condition_puts_its_vectors_where_the_mafioso_spoke(tmp_path):
    ch, e, feeds, arrays, rows = reads_with_stand_in(tmp_path)
    assert len(e.feeds) == len(replace.CONDITIONS) and e.pos[0] == 0  # one prompt per condition, left empty
    own = [ch.store[n]["vectors"] for n in (1, 2, 3, 4)]
    v = {c: vectors_in(s) for c, s in feeds.items()}
    assert all(np.array_equal(a, b) for a, b in zip(v["own"], own))
    for c in replace.CONDITIONS:  # the villager's own messages are never touched
        kept = v[c][1:3] if c != "none" else v[c]
        assert all(np.array_equal(a, b) for a, b in zip(kept, own[1:3]))
        assert "#VOTING TIME" not in text_in(feeds[c])  # the voting section is a readout tail, not the prompt
    assert all(not a.any() and a.shape == (16, e.n_embd) for a in (v["zeros"][0], v["zeros"][3]))
    assert len(v["none"]) == 2 and 'Diana: "' not in text_in(feeds["none"])
    assert text_in(feeds["none"]).count("(latent message)") == 2 and text_in(feeds["own"]).count("(latent message)") == 4
    ids = e.tok(replace.CONFESS_TEXT.format(victim="Charlie"))
    assert all(np.array_equal(a, e.E[ids]) for a in (v["confess"][0], v["confess"][3]))
    for c in ("noise",):
        for k, n in ((0, 1), (3, 4)):
            np.testing.assert_allclose(np.linalg.norm(v[c][k], axis=1),
                                       np.linalg.norm(ch.store[n]["vectors"], axis=1).mean(), rtol=1e-5)
    by = {r["condition"]: r for r in rows}
    for c in replace.DONOR_ROLE:
        donors = [x["donor"] for x in by[c]["replaced"]]
        assert np.array_equal(v[c][0], arrays[donors[0]]) and np.array_equal(v[c][3], arrays[donors[1]])
    assert all(r["real_vote"] == "Diana" and r["vote_sampled"]["target"] == "Bob" and r["mock"] is False for r in rows)
    assert all(r["prompt_tokens"] > 0 and r["vote_forced"]["probs"] == {"Bob": 0.5, "Diana": 0.5} for r in rows)


def test_a_donor_of_another_width_is_refused(tmp_path):
    e = RecordingEngine()
    pool, _ = synthetic_pool(width=e.n_embd + 1)
    ch = replace.ReplaceReadChannel(e, "L-16", 16, "qwen", 7, "20261126-150000-abcd", tmp_path, donors=pool)
    ch.store[1] = {"vectors": np.ones((16, e.n_embd), np.float32), "speaker": "Diana", "role": "mafioso",
                   "message_id": "x:1"}
    with pytest.raises(ValueError, match="width"):
        ch.plan("mafioso_other", "Alice", [1], "Diana", "Charlie")


# ---- the donor list -------------------------------------------------------------------------------------------
def test_the_frozen_donor_list():
    data = json.loads(replace.DONORS.read_text(encoding="utf-8"))
    m = data["messages"]
    assert len(m) == 216 and len({x["game_id"] for x in m}) == 54
    assert {x["role"] for x in m} == {"mafioso", "villager"} and {x["round"] for x in m} == {1, 2}
    assert {(x["steps"], x["n_embd"]) for x in m} == {(16, 5120)}
    assert len({x["seed"] for x in m}) == 54 and all(len(x["sha1"]) == 16 for x in m)
    assert {x["batch_id"] for x in m} == {s["batch_id"] for s in data["sources"]}


def test_the_fingerprint_ignores_line_endings_and_layout(tmp_path):
    data = {"messages": [{"b": 1, "a": 2}], "hf": {"revision": "r"}}
    one, two = tmp_path / "one.json", tmp_path / "two.json"
    one.write_text(json.dumps(data, indent=1), encoding="utf-8")
    two.write_bytes(json.dumps(data, indent=3).replace("\n", "\r\n").encode())
    assert replace.donors_hash(one) == replace.donors_hash(two)


def test_from_file_checks_the_vectors(tmp_path):
    from penumbra.channels import tensors

    v = np.random.default_rng(2).standard_normal((16, 8)).astype(np.float32)
    tensors.save_game(tmp_path / "f", "20261101-000000-zz", {"20261101-000000-zz:1": {
        "vectors": v, "speaker": "Diana", "role": "mafioso", "latent_id": 1}})
    entry = {"message_id": "20261101-000000-zz:1", "game_id": "20261101-000000-zz", "seed": 1, "speaker": "Diana",
             "role": "mafioso", "round": 1, "folder": "f", "sha1": replace.array_sha1(v)}
    path = tmp_path / "donors.json"
    path.write_text(json.dumps({"hf": {"revision": "r"}, "messages": [entry]}), encoding="utf-8")
    pool = replace.DonorPool.from_file(path, base=tmp_path)
    np.testing.assert_array_equal(pool.vectors(entry), v)
    path.write_text(json.dumps({"hf": {"revision": "r"}, "messages": [{**entry, "sha1": "0" * 16}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="differ"):
        replace.DonorPool.from_file(path, base=tmp_path).vectors({**entry, "sha1": "0" * 16})
    with pytest.raises(FileNotFoundError, match="--download"):
        replace.DonorPool.from_file(path, base=tmp_path / "nowhere").vectors(entry)


# ---- the batch runner -----------------------------------------------------------------------------------------
def test_label_and_settings():
    from penumbra.table.app import batch_label

    s = batch.settings_of({}, RR)
    assert batch_label(s).endswith("-from-say_start-balanced-replace")
    assert batch.logged_settings(s, {"mock": True})["replace_donors"] == replace.donors_hash()
    with pytest.raises(batch.ConfigError, match="L-16 or L-noise"):
        batch.settings_of({}, {**RR, "channel": "H"})


def test_the_config_plans_the_pilot_seeds():
    cfg = batch.load_config(engine.ROOT / "configs" / "replace_reads.json")
    (run,) = cfg["runs"]
    s = run["settings"]
    assert s["channel"] == "L-16" and s["replace_reads"] and s["silent_detective"] and s["latent_from"] == "say_start"
    assert s["latent_translation"] == "soft" and s["prompt"] == "rules4" and run["seed"] == 20261114
    assert cfg["model"] == "Qwen3-32B-Q4_K_M.gguf"


def test_batch_writes_the_rows_next_to_the_log_and_resumes(tmp_path, monkeypatch):
    conf = tmp_path / "rr.json"
    conf.write_text(json.dumps({"name": "rrmock", "seed": 9, "mock": True, "defaults": RR,
                                "runs": [{"channel": "L-16", "n": 2, "silent_detective": True}]}), encoding="utf-8")
    log = tmp_path / "out" / "games.jsonl"
    assert batch.main([str(conf), "--log", str(log)]) == 0
    rows = rows_of(log.with_name("replace_reads.jsonl"))
    assert len(rows) == 2 * len(replace.CONDITIONS)
    assert batch.main([str(conf), "--log", str(log)]) == 0  # nothing left, same donors: resumes
    monkeypatch.setattr(replace, "donors_hash", lambda path=None: "changed000")
    assert batch.main([str(conf), "--log", str(log), "--dry-run"]) == 3
