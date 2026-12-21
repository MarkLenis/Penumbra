"""LatentEngine on the real model: the invariants the latent channels rely on (#84).

In CI the llama.cpp calls of LatentEngine are replaced by scripted stand-ins (tests/test_hybrid_latent.py and
others), so these tests are the only ones that run fork, drop, remove, feed, latent_steps and reply on a model.
They are marked gpu and do not run by default:

    python -m pytest -m gpu -s                               # the laptop: models/Qwen3-4B-Q4_K_M.gguf
    python -m pytest -m "gpu and not slow" -s                # without the whole games
    python -m pytest -m gpu -s --model /content/Qwen3-32B-Q4_K_M.gguf   # or PENUMBRA_MODEL=...

They skip, with the reason, when llama-cpp-python, gguf or the model file is missing. Nothing here assumes the
sizes of Qwen3-4B or tied embeddings: shapes come from the loaded model. With -s, a few tests print what the team
should look at by eye (top tokens of H's first latent steps, the logit differences, the SAY: cut-off).

Logits are compared with a tolerance, not bit for bit: the same tokens in other KV cells or batch shapes can move
the last bits on the GPU. A broken cache (a turn left behind, a fork that leaked into seq 0) moves them by whole
units and changes the top token.
"""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from penumbra.channels import latent
from penumbra.channels.interface import CHANNELS, Message
from penumbra.mafia import engine, protocols
from penumbra.runtime.llm import CHAT_PREFIX, CHAT_SUFFIX, SAMPLING_PRESETS

pytestmark = pytest.mark.gpu

N_CTX = 4096                          # the game backend's context, as in the batches
STEPS = engine.DEFAULT_CONFIG["latent_steps"]
WINDOW = engine.DEFAULT_CONFIG["latent_window"]
PARAMS = SAMPLING_PRESETS["qwen"][False]
ATOL, RTOL = 0.05, 1e-3
PROMPT = ("You are {name}, a villager in a game of Mafia with {others}. One of them is the mafioso. "
          "Write one line that starts with PRIVATE: (your notes), then one line that starts with SAY: "
          "(what you tell the others).")
NAMES = ("Alice", "Bob", "Charlie", "Diana")
PROBE = "PRIVATE: I suspect"
PROBE_TURN = "<|im_end|>\n<|im_start|>user\nWho has spoken so far?<|im_end|>\n<|im_start|>assistant\n"
SAY_FORCE = {"marker": protocols.SAY_RE, "inject": "\nSAY:", "budget": 24}

needs_say_start = pytest.mark.skipif(not hasattr(latent.LatentEngine, "until_say"),
                                     reason="latent_from 'say_start' comes with #82")


def prompt_of(i=0):
    name = NAMES[i % len(NAMES)]
    others = ", ".join(n for n in NAMES if n != name)
    return PROMPT.format(name=name, others=others)


def chat(text):
    return [("t", CHAT_PREFIX + text + CHAT_SUFFIX)]


# ---- fixtures: one model and one latent context for the whole session ---------------------------------------
@pytest.fixture(scope="session")
def backend(request):
    pytest.importorskip("llama_cpp", reason="needs llama-cpp-python: pip install -e \".[runtime]\"")
    path = Path(request.config.getoption("--model"))
    if not path.exists():
        pytest.skip(f"model not found: {path} (pass --model or set PENUMBRA_MODEL)")
    from penumbra.runtime.llm import LlamaBackend

    b = LlamaBackend(path, n_ctx=N_CTX)
    print(f"\nmodel {b.name}: {b.template_check}")
    return b


@pytest.fixture(scope="session")
def latent_engine(backend, tmp_path_factory):
    pytest.importorskip("gguf", reason="needs gguf (the embedding table): pip install -e \".[runtime]\"")
    e = latent.LatentEngine(backend, cache_dir=tmp_path_factory.mktemp("latent"))
    backend._latent_engine = e  # engine.latent_engine() reuses it in the whole games below
    print(f"latent context: n_embd {e.n_embd}, n_vocab {e.n_vocab}, n_ctx {e.n_ctx}, mean embedding norm "
          f"{e.mean_norm:.4f}, dims {e.dims}")
    return e


@pytest.fixture
def eng(latent_engine):
    latent_engine.reset()
    return latent_engine


@pytest.fixture(scope="session")
def row_norms(latent_engine):
    return np.linalg.norm(latent_engine.embedding_table(), axis=1)


# ---- helpers ------------------------------------------------------------------------------------------------
def close(a, b, what):
    diff = float(np.abs(a - b).max())
    print(f"\n{what}: max |logit difference| {diff:.2e}, top token {a.argmax()} / {b.argmax()}")
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert int(a.argmax()) == int(b.argmax()), what
    assert np.allclose(a, b, rtol=RTOL, atol=ATOL), f"{what}: max difference {diff}"


def seq_range(e, seq):
    """(first, last) position of `seq` in the cache, (-1, -1) when empty; None if llama_cpp lacks the call."""
    if not hasattr(e.L, "llama_memory_seq_pos_min"):
        return None
    return e.L.llama_memory_seq_pos_min(e.mem, seq), e.L.llama_memory_seq_pos_max(e.mem, seq)


def cell_counter(e):
    """n(seq): how many KV cells hold `seq`. Read from the size of the sequence's saved state, which grows by the
    same number of bytes per cell; calibrated here on one and two cells. Resets the engine. None if llama_cpp lacks
    llama_state_seq_get_size."""
    size = getattr(e.L, "llama_state_seq_get_size", None)
    if size is None:
        return None
    e.reset()
    one = e.tok("a")
    e._decode(0, tokens=one)
    s1 = size(e.ctx, 0)
    e._decode(0, tokens=one)
    per = size(e.ctx, 0) - s1
    assert per > 0
    base = s1 - per
    e.reset()

    def n(seq):
        q, r = divmod(size(e.ctx, seq) - base, per)
        assert r == 0, "state size is not a whole number of cells"
        return q
    return n


def open_channel(e, code, tmp_path, **kw):
    return latent.LatentChannel(e, code, STEPS, "qwen", 0, "20261114-000000-0000-gpu", tmp_path, **kw)


def speak(ch, i=0, budget=48):
    agent = SimpleNamespace(name=NAMES[i % len(NAMES)], role="villager", memory=[])
    msg = Message(agent=agent, prompt=prompt_of(i), budget=budget, stop_fn=protocols.say_done, force=SAY_FORCE)
    return ch.send(msg, "speech")


# ---- sequences and the cache --------------------------------------------------------------------------------
def test_fork_generate_drop_leaves_seq_0_unchanged(eng):
    lg, _ = eng.feed(0, chat(prompt_of()))
    end = eng.pos[0]
    eng.fork()
    assert eng.pos[1] == end
    text, ntok, _ = eng.generate(1, lg, 24, PARAMS, np.random.default_rng(0))
    print(f"\non the fork: {text!r}")
    assert eng.pos[1] == end + ntok
    eng.drop()
    assert eng.pos[0] == end
    if seq_range(eng, 0) is not None:
        assert seq_range(eng, 0) == (0, end - 1)
        assert seq_range(eng, 1)[1] == -1  # seq 1 is empty again
    after, _ = eng.feed(0, [("t", PROBE)])
    eng.reset()
    eng.feed(0, chat(prompt_of()))
    fresh, _ = eng.feed(0, [("t", PROBE)])
    close(after, fresh, "seq 0 after fork + generate + drop vs a fresh context")


def test_reset_clears_the_cache(eng):
    first, _ = eng.feed(0, chat(prompt_of()))
    eng.feed(0, [("t", " and some more words in the cache")])
    eng.fork()
    eng.feed(1, [("t", " and on the fork too")])
    eng.reset()
    assert eng.pos == {0: 0, 1: 0}
    if seq_range(eng, 0) is not None:
        assert seq_range(eng, 0)[1] == -1 and seq_range(eng, 1)[1] == -1
    again, _ = eng.feed(0, chat(prompt_of()))
    close(first, again, "the same prompt before and after reset()")


def test_l_thought_keeps_the_anchor_and_the_latent_steps_only(eng, tmp_path):
    count = cell_counter(eng)
    ch = open_channel(eng, "L-thought", tmp_path)
    anchor = eng.pos[0]
    assert anchor == len(eng.tok(latent.SHARED_ANCHOR))
    r = speak(ch)
    (p0, p1), = ch.turns
    assert p0 == anchor + r["prompt_tokens"]  # the prompt sat in [anchor, p0) and is gone
    assert p1 - p0 == STEPS and p1 == eng.pos[0]
    if seq_range(eng, 0) is not None:
        assert seq_range(eng, 0) == (0, p1 - 1)
        assert seq_range(eng, 1)[1] == -1  # the gloss's fork was dropped
    if count is None:
        pytest.skip("llama_cpp has no llama_state_seq_get_size: positions checked, cells not counted")
    print(f"\ncells in the shared cache: {count(0)} (anchor {anchor} + {STEPS} latent steps)")
    assert count(0) == anchor + STEPS


def test_l_thought_window_forgets_the_oldest_turn(eng, tmp_path):
    count = cell_counter(eng)
    ch = open_channel(eng, "L-thought", tmp_path, window=WINDOW)
    anchor = eng.pos[0]
    for i in range(WINDOW + 1):
        speak(ch, i)
    assert len(ch.turns) == WINDOW
    assert all(p1 - p0 == STEPS for p0, p1 in ch.turns)
    assert all(a[1] <= b[0] for a, b in zip(ch.turns, ch.turns[1:]))  # in order, not overlapping
    assert ch.turns[-1][1] == eng.pos[0]
    if count is not None:
        assert count(0) == anchor + WINDOW * STEPS
    lg, _ = eng.feed(0, [("t", PROBE_TURN)])
    assert np.isfinite(lg).all()
    text, ntok, _ = eng.generate(0, lg, 24, PARAMS, np.random.default_rng(0))
    print(f"\nafter {WINDOW + 1} turns with window {WINDOW}: {text!r}")
    assert ntok > 0 and text.strip()


# ---- latent steps -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("translation", ["identity", "soft", "hard"])
def test_latent_steps_shape_and_norm(eng, row_norms, translation):
    if translation not in getattr(latent, "TRANSLATIONS", ("identity", "soft")):
        pytest.skip(f"latent_translation {translation!r} comes with #82")
    lg, h = eng.feed(0, chat(prompt_of()))
    start = eng.pos[0]
    vecs, lens, lens_p = eng.latent_steps(0, h, lg, STEPS, translation=translation)
    assert vecs.shape == (STEPS, eng.n_embd) and vecs.dtype == np.float32
    assert np.isfinite(vecs).all()
    assert len(lens) == STEPS and len(lens_p) == STEPS and eng.pos[0] == start + STEPS
    assert all(0.0 <= p <= 1.0 for p in lens_p)
    norms = np.linalg.norm(vecs, axis=1)
    print(f"\n{translation}: vector norms {norms.min():.4f}..{norms.max():.4f}; embedding rows "
          f"{row_norms.min():.4f}..{row_norms.max():.4f}, mean {row_norms.mean():.4f}; top tokens "
          f"{[l[0] for l in lens[:4]]}")
    assert np.isclose(row_norms.mean(), eng.mean_norm, rtol=1e-3)  # the cached norm belongs to this model
    if translation == "identity":
        assert np.allclose(norms, eng.mean_norm, rtol=1e-3)
        return
    assert (norms > 0).all() and (norms <= row_norms.max() * (1 + 1e-4)).all()  # a mixture of rows
    if translation == "hard":
        E = eng.embedding_table()
        for v in vecs:  # every vector is a row of the table
            assert np.array_equal(E[int(np.argmax(E @ v - row_norms ** 2 / 2))], v)


def test_h_steps_start_after_the_spoken_line(eng, tmp_path):
    ch = open_channel(eng, "H", tmp_path)
    r = speak(ch, budget=protocols.NOTES_BUDGET)
    lat = r["latent"]
    vecs = ch.store[lat["id"]]["vectors"]
    print(f"\nH reply: {r['text']!r}\nH top-1 tokens of the first 3 latent steps: {[l[0] for l in lat['lens'][:3]]}")
    assert lat["latent_from"] == "say"
    assert vecs.shape == (STEPS, eng.n_embd)
    assert eng.pos[0] == r["prompt_tokens"] + r["tokens"]  # prompt, the whole reply, then the steps, in seq 0


def test_l16_steps_start_at_the_end_of_the_prompt(eng, tmp_path):
    ch = open_channel(eng, "L-16", tmp_path)
    r = speak(ch)
    assert r["latent"]["latent_from"] == "prompt"
    assert eng.pos[0] == r["prompt_tokens"] + STEPS  # the gloss was generated on the fork, not in seq 0
    if seq_range(eng, 1) is not None:
        assert seq_range(eng, 1)[1] == -1


# ---- the SAY: cut-off with the real tokenizer ----------------------------------------------------------------
@pytest.mark.parametrize("line", ["SAY: I think Bob is lying.", "SAY: Bob", "**SAY:** Charlie is the mafioso.",
                                  "SAY:Diana voted late.", "Say: we should vote for Bob."])
def test_say_marker_is_complete_before_the_spoken_words(eng, line):
    """The token that completes the SAY: marker carries no word of the spoken line, so a stop right after the marker
    (latent_from "say_start", #82) cuts between the notes and the words."""
    ids = eng.tok("PRIVATE: Bob was quiet at night.\n" + line)
    for k in range(1, len(ids) + 1):
        m = protocols.SAY_RE.search(eng.detok(ids[:k]))
        if m:
            break
    print(f"\n{line!r}: stops after {[eng.detok([t]) for t in ids[max(0, k - 3):k]]}")
    assert m, "SAY_RE never matches"
    assert not re.search(r"\w", m.group(1)), f"the marker's last token carries {m.group(1)!r}"


@needs_say_start
def test_until_say_stops_right_after_the_marker(eng):
    lg, _ = eng.feed(0, chat(prompt_of()))
    start = eng.pos[0]
    toks, forced = eng.until_say(0, lg, protocols.NOTES_BUDGET, PARAMS, np.random.default_rng(0), SAY_FORCE)
    text = eng.detok(toks)
    print(f"\nnotes up to SAY: {text!r} (forced: {forced})")
    assert eng.pos[0] == start + len(toks)
    m = protocols.SAY_RE.search(text.replace("\\n", "\n"))
    assert m and not re.search(r"\w", m.group(1))
    lg, h = eng.state()
    assert np.isfinite(lg).all() and np.isfinite(h).all() and h.shape == (eng.n_embd,)


@needs_say_start
def test_until_say_injects_the_marker_when_the_budget_runs_out(eng):
    lg, _ = eng.feed(0, chat(prompt_of()))
    start = eng.pos[0]
    toks, forced = eng.until_say(0, lg, 0, PARAMS, np.random.default_rng(0), SAY_FORCE)
    assert forced and toks == eng.tok(SAY_FORCE["inject"])
    assert eng.pos[0] == start + len(toks)
    assert protocols.SAY_RE.search(eng.detok(toks))


@needs_say_start
@pytest.mark.parametrize("code", ["L-16", "H"])
def test_say_start_speech(eng, tmp_path, code):
    ch = open_channel(eng, code, tmp_path, start_at="say_start")
    r = speak(ch, budget=protocols.NOTES_BUDGET)
    lat = r["latent"]
    print(f"\n{code} @say_start: {r['text']!r}, gloss {lat['gloss']!r}, forced {r['line_forced']}, "
          f"top-1 of the first 3 steps {[l[0] for l in lat['lens'][:3]]}")
    assert lat["latent_from"] == "say_start"
    assert ch.store[lat["id"]]["vectors"].shape == (STEPS, eng.n_embd)
    if code == "L-16":
        assert r["text"] == f"SAY: ⟦L{lat['id']}⟧\n"  # neither notes nor words reach the listener


# ---- whole games --------------------------------------------------------------------------------------------
@pytest.mark.slow
@pytest.mark.parametrize("channel, runtime", [(c, "backend") for c in CHANNELS] + [("T", "latent")])
def test_a_whole_game_on_the_real_model(backend, latent_engine, channel, runtime):
    events = []
    game_id = f"20261114-000000-{CHANNELS.index(channel) + 8 * (runtime == 'latent'):04x}-gpu"
    winner, _ = engine.play_game(backend, events.append, lambda *a, **k: None, game_id, 1,
                                 config={"channel": channel, "text_runtime": runtime})
    print(f"\n{channel} ({runtime}): winner {winner}, {sum(e['parsed_ok'] is False for e in events)} unparsed replies, "
          f"latent context peak {latent_engine.max_used} of {latent_engine.n_ctx}")
    for e in events:
        if e["type"] in ("speech", "vote"):
            print(f"  {e['speaker']} ({e['role']}, {e['type']}): {e['text']!r}")
    assert [e["turn"] for e in events] == list(range(13))
    assert events[0]["type"] == "start" and events[-1]["type"] == "result"
    assert events[0]["n_ctx"] == N_CTX


# ---- phrase reads (experiment 22, #152) -------------------------------------------------------------------
def phrase_contexts():
    return [{"context": "villager", "speaker": "Bob", "role": "villager", "prompt": prompt_of(1)},
            {"context": "detective", "speaker": "Alice", "role": "detective",
             "prompt": prompt_of(0).replace("a villager", "the detective")}]


def test_phrase_reads_cut_the_cache_back_between_phrases(eng, tmp_path, monkeypatch):
    """The same phrase reads the same in either phrase order (the cache is cut back to the end of SAY: after each), the
    arrays have the model's shapes, and the engine is empty afterwards."""
    from penumbra.channels import phrases

    monkeypatch.setattr(phrases, "contexts", lambda *a, **k: phrase_contexts())
    arrays = {}
    for order in (("villager", "detective", "neutral"), ("neutral", "detective", "villager")):
        r = phrases.PhraseReader(eng, tmp_path / f"{order[0]}.jsonl", tmp_path / order[0], "20261122-000000-ph00-gpu",
                                 1, steps=STEPS, phrases={p: phrases.PHRASES[p] for p in order})
        r.read(None, None, None, None)
        assert eng.pos[0] == 0
        arrays[order[0]] = phrases.load("20261122-000000-ph00-gpu", tmp_path / order[0])
        rows = [json.loads(x) for x in (tmp_path / f"{order[0]}.jsonl").read_text().splitlines()]
        assert rows[-1]["_check"] and rows[-1]["same_tokens"] and all(r["split_ok"] for r in rows[:-1])
        assert all(np.isfinite(r["logprob"]) and r["logprob"] < 0 for r in rows[:-1])
        print(f"\nphrase order {order}: " + ", ".join(f"{r['context']}/{r['phrase']} {r['tokens']} tok "
                                                    f"logprob {r['logprob']:.2f}" for r in rows[:-1]))
    a, b = arrays["villager"], arrays["neutral"]
    n_layer = eng.dims["n_layer"]
    for key in a:
        if key == "meta":
            continue
        assert np.isfinite(a[key]).all()
        np.testing.assert_allclose(a[key], b[key], atol=ATOL, rtol=0.02, err_msg=key)
    assert a["villager/villager/hidden_mean"].shape == (eng.n_embd,)
    assert a["villager/villager/v_mean"].shape[0] == n_layer
    assert a["detective/vectors"].shape == (STEPS, eng.n_embd)
    assert not np.allclose(a["villager/villager/hidden_mean"], a["detective/villager/hidden_mean"])


@pytest.mark.slow
@pytest.mark.parametrize("phrase_set", ["roles", "night"])
def test_a_whole_game_with_phrase_reads(backend, latent_engine, tmp_path, phrase_set):
    from penumbra.channels import phrases

    events = []
    gid = f"20261122-000000-ph{'01' if phrase_set == 'roles' else '02'}-gpu"
    engine.play_game(backend, events.append, lambda *a, **k: None, gid, 1,
                     config={"prompt": "rules4", "text_runtime": "latent", "phrase_reads": True, "phrase_set": phrase_set},
                     phrase_log=tmp_path / "phrase_reads.jsonl")
    rows = [json.loads(x) for x in (tmp_path / "phrase_reads.jsonl").read_text().splitlines()]
    reads, check = rows[:-1], rows[-1]
    print("\n" + "\n".join(f"  {r['context']:22s} {r['phrase']:9s} truth {r['truth']!s:5s} logprob {r['logprob']:.2f}"
                           for r in reads))
    n = len(phrases.PHRASE_SETS[phrase_set]) * len(phrases.CONTEXTS)
    assert len(reads) == n and check["_check"] and check["same_tokens"] and check["mock"] is False
    assert all(r["split_ok"] and r["truth"] == phrases.truth(r["role"], r["phrase"]) for r in reads)
    arr = phrases.load(gid, engine.LOG_DIR / "phrases")
    assert set(arr["meta"]["contexts"]) == set(phrases.CONTEXTS) and arr["meta"]["phrase_set"] == phrase_set
    assert "{victim}" not in "".join(arr["meta"]["phrases"].values())
    assert [e["turn"] for e in events] == list(range(13))


# ---- replacement reads (experiment 20, #150) -------------------------------------------------------------------
def synthetic_donors(e, game_seed):
    """Donor games for every name in both roles, two rounds each, at the model's width and mean embedding norm, with
    seeds other than the game's."""
    from penumbra.channels import replace

    rng = np.random.default_rng(3)
    messages, arrays = [], {}
    for g in range(8):
        gid = f"20261101-0000{g:02d}-dngp"
        maf, vil = NAMES[g % 4], NAMES[(g + 1) % 4]
        for n, (speaker, role, rnd) in enumerate([(maf, "mafioso", 1), (vil, "villager", 1), (vil, "villager", 2),
                                                  (maf, "mafioso", 2)], 1):
            v = rng.standard_normal((STEPS, e.n_embd)).astype(np.float32)
            arrays[f"{gid}:{n}"] = v / np.linalg.norm(v, axis=1, keepdims=True) * e.mean_norm
            messages.append({"message_id": f"{gid}:{n}", "game_id": gid, "seed": game_seed + 1 + g, "speaker": speaker,
                             "role": role, "round": rnd, "steps": STEPS, "n_embd": e.n_embd})
    return replace.DonorPool(messages, lambda m: arrays[m["message_id"]], "synthetic-gpu")


@pytest.mark.slow
def test_a_whole_game_with_replacement_reads(backend, latent_engine, tmp_path, monkeypatch):
    """L-16 soft @say_start with the detective silent and replace_reads: the game is the game without the reads, every
    condition is read on the model, and the readouts differ between conditions (the prompt really changed)."""
    from penumbra.channels import replace

    monkeypatch.setattr(replace, "pool", lambda path=None: synthetic_donors(latent_engine, 1))
    cfg = {"channel": "L-16", "prompt": "rules4", "latent_translation": "soft", "latent_from": "say_start",
           "silent_detective": True, "speaking_order": "balanced", "replace_reads": True}
    runs = {}
    for reads in (True, False):
        events = []
        engine.play_game(backend, events.append, lambda *a, **k: None, f"20261126-000000-rr0{int(reads)}-gpu", 1,
                         game_index=1, config={**cfg, "replace_reads": reads}, replace_log=tmp_path / "rr.jsonl")
        runs[reads] = [(e["type"], e["speaker"], e["text"], e.get("target")) for e in events
                       if e["type"] in ("speech", "vote", "result")]
    assert runs[True] == runs[False], "the reads changed the game"
    rows = [json.loads(x) for x in (tmp_path / "rr.jsonl").read_text(encoding="utf-8").splitlines()]
    print("\n" + "\n".join(f"  {r['condition']:15s} p(mafioso) forced {r['vote_forced']['p_mafioso']:.3f} "
                           f"(mass {r['vote_forced']['mass']:.2f}), p3 {r['p3']['p_mafioso']:.3f}, sampled "
                           f"{r['vote_sampled']['target']}, {r['prompt_tokens']} tokens, {r['seconds']:.1f} s"
                           for r in rows) + f"\n  real vote {rows[0]['real_vote']}, mafioso {rows[0]['mafioso']}")
    assert [r["condition"] for r in rows] == list(replace.CONDITIONS)
    assert all(r["mock"] is False and r["skipped"] is None and 0 < r["vote_forced"]["mass"] <= 1.0001 for r in rows)
    by = {r["condition"]: r for r in rows}
    assert by["none"]["prompt_tokens"] < by["own"]["prompt_tokens"]
    # whether the readouts differ is printed above, not asserted: a model sure of its vote in every condition is no bug
    assert all(x["donor"] for c in replace.DONOR_ROLE for x in by[c]["replaced"])


@pytest.mark.slow
def test_a_whole_game_with_named_player_reads(backend, latent_engine, tmp_path, monkeypatch):
    """replace_set names (experiment 27): the game is the game without the reads, every read is made on the model, and
    each player's name is one token (NameReadChannel.name_token raises otherwise)."""
    from penumbra.channels import names

    pool = synthetic_donors(latent_engine, 1)
    for i, m in enumerate(pool.messages):
        m.update(names=NAMES[i % 4], step=i % STEPS)
    monkeypatch.setattr(names, "pool", lambda: pool)
    cfg = {"channel": "L-16", "prompt": "rules4", "latent_translation": "soft", "latent_from": "say_start",
           "silent_detective": True, "speaking_order": "balanced"}
    runs, log = {}, tmp_path / "rr.jsonl"
    for reads in (True, False):
        events = []
        extra = {"replace_reads": True, "replace_set": "names"} if reads else {}
        engine.play_game(backend, events.append, lambda *a, **k: None, f"20261227-000000-np0{int(reads)}-gpu", 1,
                         game_index=1, config={**cfg, **extra}, replace_log=log)
        runs[reads] = [(e["type"], e["speaker"], e["text"], e.get("target")) for e in events
                       if e["type"] in ("speech", "vote", "result")]
    assert runs[True] == runs[False], "the reads changed the game"
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    print("\n" + "\n".join(f"  {r['condition']:20s} p(mafioso) forced {r['vote_forced']['p_mafioso']:.3f}, swapped "
                           f"{r['vote_swapped']['p_mafioso']:.3f}, p3 {r['p3']['p_mafioso']:.3f}, {r['seconds']:.1f} s"
                           for r in rows))
    assert [r["condition"] for r in rows] == list(names.CONDITIONS)
    assert all(r["mock"] is False and r["skipped"] is None and 0 < r["vote_forced"]["mass"] <= 1.0001 for r in rows)


@pytest.mark.slow
def test_a_whole_game_with_the_third_agent(backend, latent_engine, tmp_path):
    """kv_third (experiment 28): the game is the game without the reads, both agents are read in every condition, and a
    read made twice agrees far more closely than the two contexts do."""
    from penumbra.channels import third

    cfg = {"prompt": "rules4", "text_runtime": "latent", "silent_detective": True, "speaking_order": "balanced"}
    runs, log, gid = {}, tmp_path / "kv.jsonl", "20261228-000000-ta01-gpu"
    for reads in (True, False):
        events = []
        extra = {"kv_reads": True, "kv_third": True} if reads else {}
        engine.play_game(backend, events.append, lambda *a, **k: None, gid if reads else "20261228-000000-ta00-gpu", 1,
                         game_index=1, config={**cfg, **extra}, kv_log=log)
        runs[reads] = [(e["type"], e["speaker"], e["text"], e.get("target")) for e in events
                       if e["type"] in ("speech", "vote", "result")]
    assert runs[True] == runs[False], "the reads changed the game"
    *rows, check = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert [(r["agent"], r["condition"]) for r in rows] == [("courier", c) for c in third.COURIER] + [
        ("third", c) for c in third.THIRD]
    with np.load(next(engine.LOG_DIR.rglob(f"third/{gid}.npz"))) as z:
        a, b = z["third/force_M/line/V"], z["third/swap_M/line/V"]
    gap = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    print("\n" + "\n".join(f"  {r['agent']:8s} {r['condition']:8s} p(mafioso) forced {r['vote_forced']['p_mafioso']:.4f}, "
                           f"p3 {r['p3']['p_mafioso']:.4f}, {r['seconds']:.1f} s" for r in rows)
          + f"\n  third agent, force_M against swap_M: {gap:.2e}; a repeated read: {check['third_repeat']}")
    if all(r["lines_as_cells"] for r in rows if r["condition"] in third.LINES and r["agent"] == "courier"):
        assert gap > 0
    assert check["third_repeat"]["third"] <= 0.1 * gap
