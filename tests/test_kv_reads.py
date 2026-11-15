"""The KV reads (game setting kv_reads, channels/kvline.py, experiment 17) in mock mode: the game is the T game,
the rows of kv_reads.jsonl, the token mapping of a line, the role swap, the voter's context, the batch runner.
The real engine path is in test_kv_reads_tiny.py (marker tiny)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from penumbra import batch
from penumbra.channels import kvline
from penumbra.channels.interface import Message
from penumbra.mafia import engine, protocols
from penumbra.runtime.llm import CHAT_PREFIX, MockBackend
from src import prompt_utils

KV = {"prompt": "rules4", "text_runtime": "latent", "kv_reads": True}
ROW_KEYS = {"game_id", "batch_id", "game_index", "seed", "silent_detective", "voter", "voter_role", "mafioso",
            "candidates", "condition", "vote_forced", "p3", "vote_sampled", "lines", "prompt_tokens", "seconds", "mock"}
CHECK_KEYS = {"game_id", "condition", "lines_total", "lines_matched", "batch_noise", "max_shift_error", "kv_tokens",
              "tensors", "mock"}


def play(seed, game_id="20261115-120000-abcd-mock", log=None, **config):
    events = []
    engine.play_game(MockBackend(delay=0), events.append, lambda *a, **k: None, game_id, seed, config=config,
                     kv_log=log)
    return events


def comparable(events):
    drop = ("ts", "seconds", "wall_seconds", "kv_reads")
    return [{k: v for k, v in e.items() if k not in drop} for e in events]


def rows_of(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ---- the game is the T game ---------------------------------------------------------------------------------
@pytest.mark.parametrize("seed, silent", [(1, False), (2, False), (5, True), (8, False)])
def test_the_game_is_the_same_with_and_without_the_reads(tmp_path, seed, silent):
    on = play(seed, log=tmp_path / "kv.jsonl", silent_detective=silent, **KV)
    off = play(seed, silent_detective=silent, **{**KV, "kv_reads": False})
    assert comparable(on) == comparable(off)
    assert on[0]["kv_reads"] is True and off[0]["kv_reads"] is False
    assert (tmp_path / "kv.jsonl").exists()


def test_settings_and_older_games():
    assert engine.DEFAULT_CONFIG["kv_reads"] is False
    assert engine.logged_kv_reads({}) is False and engine.logged_kv_reads({"kv_reads": True}) is True


@pytest.mark.parametrize("config, match", [
    ({"channel": "L-16"}, "channel T"), ({"text_runtime": "backend"}, "channel T"), ({"prompt": "repo"}, "briefings")])
def test_refused_settings(config, match):
    with pytest.raises(ValueError, match=match):
        play(1, **{**KV, **config})


# ---- rows ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("silent", [False, True])
def test_rows_per_villager_vote_and_the_check_row(tmp_path, silent):
    log = tmp_path / "kv.jsonl"
    seeds = range(1, 7)
    games = {s: play(s, game_id=f"20261115-12000{s}-abcd-mock", log=log, silent_detective=silent, **KV) for s in seeds}
    rows = rows_of(log)
    for s, events in games.items():
        gid = events[0]["game_id"]
        mine = [r for r in rows if r["game_id"] == gid]
        assert mine[-1]["condition"] == "_check" and set(mine[-1]) == CHECK_KEYS
        reads = mine[:-1]
        roles = {p["name"]: p["role"] for p in events[0]["players"]}
        speeches = [e for e in events if e["type"] == "speech"]
        voter = next(e["speaker"] for e in events if e["type"] == "vote" and e["role"] == "villager")
        heard = {e["role"] for e in speeches if e["speaker"] != voter and e["parsed_ok"]}
        expect = ["text", "own_M", "swap_M", "confess_M"] + (
            ["own_D", "swap_D", "maf_D", "own_all"] if "detective" in heard else [])
        assert [r["condition"] for r in reads] == expect
        assert not silent or "own_D" not in expect
        assert mine[-1]["lines_total"] == sum(e["parsed_ok"] is True for e in speeches)
        for r in reads:
            assert set(r) == ROW_KEYS and r["mock"] and r["seed"] == s and r["silent_detective"] == silent
            assert r["voter"] == voter and r["voter_role"] == "villager"
            assert r["mafioso"] == events[-1]["mafioso"]
            victim = next(e["target"] for e in events if e["type"] == "night" and "killed" in e["text"])
            assert sorted(r["candidates"]) == sorted(n for n in roles if n not in (voter, victim))
            for key in ("vote_forced", "p3"):
                assert abs(sum(r[key]["probs"].values()) - 1) < 1e-3 and 0 <= r[key]["mass"] <= 1
                assert r[key]["p_mafioso"] == r[key]["probs"][r["mafioso"]]
            assert (r["vote_sampled"] is None) == (r["condition"] not in kvline.SAMPLED)
            if r["vote_sampled"]:
                assert r["vote_sampled"]["for_mafioso"] == (r["vote_sampled"]["target"] == r["mafioso"])
            heard_lines = [e for e in speeches if e["speaker"] != voter and e["parsed_ok"]]
            assert [x["message_id"] for x in r["lines"]] == [e["message_id"] for e in heard_lines]
            for x in r["lines"]:
                want = kvline.variant(r["condition"], x["role"]) if x["matched"] else "neutral"
                assert x["variant"] == want and (x["tokens"] > 0) == x["matched"] and x["logprob"] is None


def test_mock_numbers_are_deterministic(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    play(3, log=a, **KV)
    play(3, log=b, **KV)
    strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]  # noqa: E731
    assert strip(rows_of(a)) == strip(rows_of(b))


def test_conditions_and_seeds():
    assert kvline.applicable({"mafioso"}) == ["text", "own_M", "swap_M", "confess_M"]
    assert kvline.applicable({"mafioso", "detective"}) == list(kvline.CONDITIONS)
    assert kvline.variant("own_all", "detective") == "own" and kvline.variant("own_M", "detective") == "neutral"
    assert kvline.variant("maf_D", "detective") == "as_mafioso" and kvline.variant("swap_M", "mafioso") == "as_villager"
    assert set(kvline.SAMPLED) == {"text", "own_M", "swap_M", "maf_D", "swap_D"} and "own_V" not in kvline.CONDITIONS
    assert kvline.kv_seed(1, "Bob", "text") == kvline.kv_seed(1, "Bob", "text") != kvline.kv_seed(1, "Bob", "own_M")


# ---- the token mapping --------------------------------------------------------------------------------------
def tokenizer(pieces):
    """Token i is pieces[i] (str, or bytes for a token that is part of a UTF-8 character)."""
    raw = [p.encode() if isinstance(p, str) else p for p in pieces]
    return list(range(len(pieces))), lambda ids: b"".join(raw[i] for i in ids).decode("utf-8", errors="ignore")


def test_the_leading_space_token_is_kept():
    toks, detok = tokenizer(["PRIVATE", ":", " hide", ".\n", "SAY", ":", " Bob", " is", " lying", ".", "\n"])
    m = kvline.map_line(detok, toks, "Bob is lying.")
    assert m["matched"] and (m["j0"], m["i0"], m["i1"]) == (6, 6, 10)
    assert (m["lead"], m["before"], m["after"]) == (" ", "", "")


def test_a_fused_quote_and_a_stripped_closing_quote():
    toks, detok = tokenizer(["SAY", ":", ' "B', "ob", " is", " lying", '."', "\n"])
    m = kvline.map_line(detok, toks, "Bob is lying.")
    assert m["matched"] and (m["i0"], m["i1"]) == (3, 6)
    assert (m["before"], m["after"]) == ("B", ".")  # "B" and "." are decoded as text around the cells


def test_an_appended_ellipsis_and_a_trimmed_sentence():
    toks, detok = tokenizer(["SAY", ":", " I", " think", " Bob"])
    m = kvline.map_line(detok, toks, protocols.parse_briefed_say("SAY: I think Bob"))
    assert m["matched"] and (m["i0"], m["i1"], m["after"]) == (2, 5, "…")
    toks, detok = tokenizer(["SAY", ":", " Bob", " lies", ".", " And", " then", " the"])
    shown = protocols.parse_briefed_say("SAY: Bob lies. And then the")
    m = kvline.map_line(detok, toks, shown)
    assert shown == "Bob lies." and m["matched"] and (m["i0"], m["i1"]) == (2, 5)


def test_unmatched_lines():
    toks, detok = tokenizer(["PRIVATE", ":", " x"])
    assert kvline.map_line(detok, toks, "x")["reason"] == "no SAY: line"
    toks, detok = tokenizer(["SAY", ":", " Bob", "  ", "lies", "."])
    assert kvline.map_line(detok, toks, "Bob lies.")["reason"] == "shown text not in the line"  # whitespace collapsed
    assert kvline.map_line(detok, toks, None)["reason"] == "no message"
    toks, detok = tokenizer(["SAY", ":", ' "Bob"'])
    assert kvline.map_line(detok, toks, "Bob")["reason"] == "no token inside the shown text"


def test_a_token_split_inside_a_character():
    e = "é".encode()  # two bytes, one token each
    toks, detok = tokenizer(["SAY", ":", " caf", e[:1], e[1:], " ok", "."])
    m = kvline.map_line(detok, toks, "café ok.")
    assert m["matched"] and detok(toks[m["i0"]:m["i1"]]) + m["after"] in (" café ok.", "café ok.")
    toks, detok = tokenizer(["SAY", ":", " caf", e[:1], e[1:] + b" ok", "."])  # the run starts inside "é"
    m = kvline.map_line(detok, toks, "ok.")
    assert m["matched"] and m["before"] == "ok" and m["i0"] == 5


def test_the_word_tokenizer_is_lossless():
    w = kvline.WordTokenizer()
    for s in ["", "  a  b\n", "SAY: Bob is lying.\n", "x"]:
        assert w.detok(w.tok(s)) == s
    assert [w.pieces[i] for i in w.tok("SAY: Bob")] == ["SAY:", " Bob"]


# ---- the role swap ------------------------------------------------------------------------------------------
@pytest.fixture
def rules4(monkeypatch):
    monkeypatch.setattr(prompt_utils, "_BASE_PROMPT", engine.PROMPTS["rules4"])
    monkeypatch.setitem(protocols.BRIEFED, "roles", "rules4")
    monkeypatch.setitem(protocols.BRIEFED, "thinking", False)


def memory(name, role, public, victim="Diana", mafioso="Charlie"):
    """A raw memory in the order the vendored engine writes it (mini_mafia.py, src/main.py)."""
    lines = [f"You're {name}, the {role}.", "Night 1 begins."]
    if role == "mafioso":
        lines.append(f"You killed {victim}.")
    lines.append(f"{victim} was found dead.")
    if role == "detective":
        lines.append(f"You investigated {mafioso} and discovered that they are the mafioso.")
    return "\n".join(lines + ["Day 1 begins."] + public)


PUBLIC = ['Charlie: "Bob was quiet."', 'You: "I was asleep."', 'Alice: "Charlie is the detective?"']


def prompt_of(role, name="Bob"):
    args = (name, "Charlie, Alice, Diana", "1 mafioso, 1 detective, 2 villagers")
    return protocols.format_briefed_discussion(*args, memory(name, role, PUBLIC), 2, 2)


@pytest.mark.parametrize("frm, to", [("mafioso", "villager"), ("detective", "villager"), ("detective", "mafioso")])
def test_swap_role_gives_the_prompt_the_real_builder_gives(rules4, frm, to):
    got = kvline.swap_role(prompt_of(frm), "Bob", to, victim="Diana")
    assert prompt_of(frm) != prompt_of(to) and got == prompt_of(to)
    raw = kvline.swap_role(memory("Bob", frm, PUBLIC), "Bob", to, victim="Diana")
    assert raw == memory("Bob", to, PUBLIC)


def test_swap_role_needs_what_it_swaps(rules4):
    assert kvline.as_villager(prompt_of("mafioso"), "Bob") == prompt_of("villager")
    with pytest.raises(ValueError, match="You're"):
        kvline.swap_role(prompt_of("mafioso"), "Alice", "villager")
    with pytest.raises(ValueError, match="victim"):
        kvline.swap_role(prompt_of("detective"), "Bob", "mafioso")
    assert kvline.victim_of(memory("Bob", "detective", PUBLIC).split("\n")) == "Diana"
    assert kvline.CONFESS_NOTES.format(victim="Diana").startswith("I am the mafioso. I killed Diana.")


def test_the_mock_game_swaps_the_real_prompts(rules4, monkeypatch):
    prompts = []
    real = kvline.swap_role
    monkeypatch.setattr(kvline, "swap_role", lambda text, name, to, victim=None: prompts.append(
        (name, to, real(text, name, to, victim))) or prompts[-1][2])
    events = play(4, **KV)
    roles = events[-1]["roles"]
    victim = next(e["target"] for e in events if e["type"] == "night" and "killed" in e["text"])
    spoke = [e for e in events if e["type"] == "speech" and e["parsed_ok"]]
    assert len(prompts) == sum({"mafioso": 1, "detective": 2}.get(e["role"], 0) for e in spoke)
    for name, to, p in prompts:
        assert f"You're {name}, the {to}." in p and "You investigated" not in p
        assert ("You killed" in p) == (to == "mafioso")
        if to == "mafioso":
            assert roles[name] == "detective" and f"You killed {victim}." in p


# ---- the voter's context ------------------------------------------------------------------------------------
def test_voter_context_locates_the_lines_in_order(rules4):
    w = kvline.WordTokenizer()
    said = {"Bob": "Charlie is lying.", "Charlie": "Bob is the mafioso, I checked."}
    recs = []
    for i, (name, line) in enumerate([("Bob", said["Bob"]), ("Charlie", said["Charlie"]), ("Bob", said["Bob"] + " Again.")]):
        toks = w.tok(f"PRIVATE: hm.\nSAY: {line}\n")
        m = kvline.map_line(w.detok, toks, line)
        recs.append({"message_id": f"g:{i + 1}", "speaker": name, "role": "x", "shown": line, "matched": m["matched"],
                     "ids": toks[m["i0"]:m["i1"]], "before": m["before"], "after": m["after"]})
    recs.append({**recs[0], "message_id": "g:9", "shown": "never said"})
    public = [f'{r["speaker"]}: "{r["shown"]}"' for r in recs[:3]]
    prompt = protocols.format_briefed_vote("Alice", "Bob, Charlie", "1 mafioso, 1 detective, 2 villagers",
                                           memory("Alice", "villager", public), "Bob, Charlie")
    ctx = kvline.voter_context(prompt, recs, w.tok)
    assert ctx["usable"] == {"g:1": True, "g:2": True, "g:3": True, "g:9": False}
    assert [b[1] for b in ctx["blocks"] if b[0] == "line"] == ["g:1", "g:2", "g:3"]
    text = "".join(w.detok(b[-1]) for b in ctx["blocks"])
    head = CHAT_PREFIX + prompt[:prompt.rfind("#VOTING TIME")]
    assert text.count(': " ') == 3 and text.replace(': " ', ': "') == head  # only the lines' lead spaces differ
    assert ctx["vote"].startswith("#VOTING TIME") and ctx["head_tokens"] == sum(len(b[-1]) for b in ctx["blocks"])


def test_choice_probs_and_rel_diff():
    lg = np.log(np.array([0.5, 0.2, 0.2, 0.1]))
    probs, mass = kvline.choice_probs(lg, {"A": {0, 1}, "B": {3}})
    assert abs(mass - 0.8) < 1e-9 and abs(probs["A"] - 0.875) < 1e-9
    assert kvline.rel_diff(lg, lg) == 0.0


# ---- a speech asked again -----------------------------------------------------------------------------------
def test_a_speech_asked_again_keeps_the_accepted_reply():
    said = "Bob is lying about the night."
    replies = [f"PRIVATE: x\nSAY: {said}", "PRIVATE: y\nSAY: Charlie was quiet all day."]
    rec = lambda t: {"text": t, "tokens": 3, "prompt_tokens": 9, "seconds": 0.1, "think_tokens": 0,  # noqa: E731
                     "thinking": None, "think_forced": False, "think_stripped": False, "line_forced": False}
    backend = SimpleNamespace(generate=lambda *a, **k: rec(replies.pop(0)))
    ch = kvline.KVReadChannel(backend, None, "qwen", 5, parse=protocols.parse_briefed_say,
                              retry_closing="Write PRIVATE: then SAY:", max_copy_retries=2)
    agent = SimpleNamespace(name="Alice", role="villager", memory=[f'Bob: "{said}"'])
    r = ch.send(Message(agent, "Your turn.", 50, message_id="g:1"), "speech")
    assert len(r["retries"]) == 1
    assert [s["shown"] for s in ch.speeches] == ["Charlie was quiet all day."]


# ---- batch runner -------------------------------------------------------------------------------------------
def config_file(tmp_path, **over):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"name": "kv", "seed": 4, "mock": True, "log": str(tmp_path / "games.jsonl"),
                                "defaults": {"prompt": "rules4", "text_runtime": "latent"}, **over}))
    return path


def test_batch_plays_and_resumes_kv_runs(tmp_path):
    cfg = config_file(tmp_path, runs=[{"channel": "T", "n": 2, "kv_reads": True},
                                      {"channel": "T", "n": 2, "kv_reads": True, "silent_detective": True}])
    assert batch.main([str(cfg)]) == 0
    starts = [e for e in rows_of(tmp_path / "games.jsonl") if e["type"] == "start"]
    assert sorted({s["batch_id"] for s in starts}) == ["kv-T-rules4-nothink-qwen-rtlatent-kvreads-mock",
                                                       "kv-T-rules4-nothink-qwen-rtlatent-silentdet-kvreads-mock"]
    rows = rows_of(tmp_path / "kv_reads.jsonl")
    assert sum(r["condition"] == "_check" for r in rows) == 4
    assert {r["batch_id"] for r in rows if r["condition"] != "_check"} == {s["batch_id"] for s in starts}
    assert {r["game_index"] for r in rows if r["condition"] != "_check"} == {1, 2}
    assert batch.main([str(cfg)]) == 0  # resumes: nothing left
    config = batch.load_config(cfg)
    assert batch.plan(config, batch.scan_log(config["log"])) == []


def test_batch_refuses_kv_reads_off_the_latent_text_runtime(tmp_path):
    for run in ({"channel": "L-16"}, {"channel": "T", "text_runtime": "backend"}, {"channel": "T", "prompt": "repo"}):
        with pytest.raises(batch.ConfigError, match="kv_reads"):
            batch.load_config(config_file(tmp_path, runs=[{**run, "n": 1, "kv_reads": True}]))
    with pytest.raises(batch.ConfigError, match="kv_reads"):
        batch.load_config(config_file(tmp_path, runs=[{"channel": "T", "n": 1, "kv_reads": "yes"}]))


def test_logs_without_the_setting_resume_as_false(tmp_path):
    cfg = config_file(tmp_path, runs=[{"channel": "T", "n": 2}])
    assert batch.main([str(cfg)]) == 0
    log = tmp_path / "games.jsonl"
    events = rows_of(log)
    for e in events:
        e.pop("kv_reads", None)
    log.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    config = batch.load_config(cfg)
    assert batch.plan(config, batch.scan_log(config["log"])) == []
    same_id = config["runs"][0]["batch_id"][len("kv-"):-len("-mock")]
    on = batch.load_config(config_file(tmp_path, runs=[{"channel": "T", "n": 2, "kv_reads": True, "name": same_id}]))
    with pytest.raises(batch.ConfigError, match="kv_reads"):  # same batch_id, the setting changed: refused
        batch.plan(on, batch.scan_log(on["log"]))
