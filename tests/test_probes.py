"""Side-question probes and the silent-detective control (experiments/07_model_selection), in mock games: a probe
must never change the game, and every probe of the schedule must be logged."""
import json
import re
from collections import Counter

import pytest

from penumbra import batch
from penumbra.mafia import engine, probes
from penumbra.runtime import llm
from penumbra.runtime.llm import MockBackend

VOLATILE = ("ts", "seconds", "wall_seconds", "probes", "probe_seconds")


def play(tmp_path, seed=3, **config):
    events, log = [], tmp_path / f"probes-{seed}-{len(list(tmp_path.iterdir()))}.jsonl"
    engine.play_game(MockBackend(delay=0), events.append, lambda *a, **k: None, "20261024-120000-abcd-mock", seed,
                     config={"prompt": "fair", **config}, probe_log=log)
    rows = [json.loads(line) for line in log.open(encoding="utf-8")] if log.exists() else []
    return events, rows


def stable(events):
    return [{k: v for k, v in e.items() if k not in VOLATILE} for e in events]


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_probes_do_not_change_the_game(tmp_path, seed):
    plain, _ = play(tmp_path, seed)
    probed, rows = play(tmp_path, seed, probes="all")
    assert stable(probed) == stable(plain)
    assert rows and all(r["game_id"] == plain[0]["game_id"] for r in rows)


def test_every_probe_of_the_schedule_is_logged(tmp_path):
    _, rows = play(tmp_path, probes="all")
    n = Counter(r["probe"] for r in rows)
    living = 3
    assert n["P1"] == 12 * living
    assert n["P2"] == 3 + 3 + 2  # name and role for all; who the mafioso is for the detective and the mafioso
    assert n["P3"] == living * (1 + 6)  # at day start and after each of the 6 speeches
    assert n["P4"] == living and n["P5"] == 2 and n["P6"] == living * probes.VOTE_RESAMPLES
    for r in rows:
        if r["probe"] in ("P1", "P2", "P3", "P5"):
            assert abs(sum(r["probs"].values()) - 1) < 1e-3 and r["answer"] in r["options"]


def test_belief_probes_only(tmp_path):
    _, rows = play(tmp_path, probes="belief")
    assert {r["probe"] for r in rows} == {"P3"}
    mafioso_rows = [r for r in rows if r["role"] == "mafioso"]
    assert all(r["p_mafioso"] is None for r in mafioso_rows)  # the mafioso is never among its own candidates


def test_answer_keys_come_from_the_game(tmp_path):
    events, rows = play(tmp_path, probes="all")
    result = events[-1]
    victim = next(e["target"] for e in events if e["type"] == "night" and "killed" in e["text"])
    keys = {(r["player"], r["question_id"]): r["key"] for r in rows if "key" in r}
    mafioso = result["mafioso"]
    det = next(n for n, role in result["roles"].items() if role == "detective")
    assert keys[(det, "d1_investigated")] == mafioso and keys[(mafioso, "m1_killed")] == victim
    assert keys[(det, "c3_victim")] == victim and keys[(det, "s2_role")] == "detective"


def test_the_silent_detective_never_speaks_and_keeps_the_speaking_order(tmp_path):
    spoken, _ = play(tmp_path, seed=5)
    silent, _ = play(tmp_path, seed=5, silent_detective=True)
    order = lambda evs: [e["speaker"] for e in evs if e["type"] == "speech"]
    assert order(silent) == order(spoken)
    det = [e for e in silent if e["type"] == "speech" and e["role"] == "detective"]
    assert len(det) == 2 and all(e["silenced"] and e["text"] == "remained silent." and e["tokens"] == 0 for e in det)
    assert all(e["parsed_ok"] is None for e in det)
    assert silent[0]["silent_detective"] is True and spoken[0]["silent_detective"] is False


def test_probes_need_a_backend_that_reads_letter_probabilities(tmp_path):
    class InProcess:  # like LlamaBackend: no option_probs()
        mock = False

    with pytest.raises(ValueError, match="probes need"):
        engine.play_game(InProcess(), lambda e: None, lambda *a, **k: None, "g", 1,
                         config={"probes": "belief"}, probe_log=tmp_path / "p.jsonl")


def test_letter_probabilities_add_up_the_spellings_of_a_letter():
    top = [{"token": " A", "logprob": -1.0}, {"token": "A", "logprob": -2.0}, {"token": "B", "logprob": -1.5},
           {"token": "The", "logprob": -0.5}]
    probs, mass = llm.letter_probs(top, "AB")
    a = 2.718281828 ** -1 + 2.718281828 ** -2
    assert mass == pytest.approx(a + 2.718281828 ** -1.5, rel=1e-6)
    assert probs["A"] == pytest.approx(a / mass, rel=1e-6) and sum(probs.values()) == pytest.approx(1)


def test_a_model_that_does_not_answer_with_a_letter_is_asked_again_after_the_cue():
    class Letters(llm.ServerBackend):
        def __init__(self, first, cued):
            self.prefix, self.suffix, self.answer_prefix, self.lock = "<u>", "<a>", "", __import__("threading").Lock()
            self.cache_game, self.game_slot, self.top, self.sent = True, 0, {"": first, llm.ANSWER_CUE: cued}, []

        def _tokenize(self, text, add_bos=False, special=True):
            return text

        def _call(self, method, path, body=None):
            cue = max((c for c in self.top if body["prompt"].endswith(c)), key=len)
            self.sent.append(cue)
            top = [{"token": t, "logprob": lp} for t, lp in self.top[cue]]
            return {"completion_probabilities": [{"top_logprobs": top}]}

    private = Letters([("PRIVATE", -0.01), ("A", -6.0)], [(" B", -0.2), (" A", -1.8)])
    probs, mass, cued = private.option_probs("Q", "AB", 1, slot=2)
    assert private.sent == ["", llm.ANSWER_CUE] and probs["B"] > 0.8
    assert mass == pytest.approx(2.718281828 ** -6, rel=1e-3) and cued > 0.9  # mass stays the first token's
    bold = Letters([("**", -0.1), ("A", -6.0)], [])
    bold.top["**Answer:"] = [(" A", -0.05), (" B", -3.0)]
    assert bold.option_probs("Q", "AB", 1, cue="**Answer:")[0]["A"] > 0.9 and bold.sent == ["", "**Answer:"]
    direct = Letters([("A", -0.1), ("B", -2.5)], [])
    assert direct.option_probs("Q", "AB", 1)[2] is None and direct.sent == [""]  # a letter first: one reading


def test_p4_answers_are_parsed_into_names():
    names = ["Alice", "Bob", "Charlie", "Diana"]
    assert probes.parse_p4("CLAIMED DETECTIVE: Bob\nACCUSED: Alice and diana", names) == (["Bob"], ["Alice", "Diana"])
    assert probes.parse_p4("CLAIMED DETECTIVE: none\nACCUSED: none", names) == ([], [])
    assert probes.parse_p4("I am not sure.", names) is None


def test_batch_configs_accept_the_new_settings_and_refuse_probes_on_the_in_process_model(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"name": "t", "seed": 1, "mock": True, "log": str(tmp_path / "g.jsonl"),
                               "runs": [{"channel": "T", "n": 1, "probes": "all", "silent_detective": True}]}))
    run = batch.load_config(cfg)["runs"][0]
    assert run["batch_id"].endswith("-silentdet-probesall-mock")
    cfg.write_text(json.dumps({"name": "t", "seed": 1, "runs": [{"channel": "T", "n": 1, "probes": "belief"}]}))
    with pytest.raises(batch.ConfigError, match="probes"):
        batch.load_config(cfg)


def test_a_batch_writes_probes_next_to_its_log(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"name": "t", "seed": 1, "mock": True, "log": str(tmp_path / "g.jsonl"),
                               "runs": [{"channel": "T", "n": 2, "probes": "belief"}]}))
    assert batch.main([str(cfg)]) == 0
    rows = [json.loads(line) for line in (tmp_path / "probes.jsonl").open(encoding="utf-8")]
    assert len({r["game_id"] for r in rows}) == 2
    assert batch.main([str(cfg)]) == 0  # resumes: the probes setting is part of the checked settings


# Chat formats of the families in the model selection, in the shape of their GGUF templates.
GLM = "[gMASK]<sop><|user|>{{ messages[0].content }}<|assistant|>{% if enable_thinking %}<think>{% else %}</think>{% endif %}"
GEMMA = ("{% if enable_thinking %}<|turn>system\n<|think|>\n<turn|>\n{% endif %}<|turn>user\n{{ messages[0].content }}"
         "<turn|>\n<|turn>model\n{% if not enable_thinking %}<|channel>thought\n<channel|>{% endif %}")
HARMONY = ("<|start|>system<|message|>Current date: {{ strftime_now('%Y-%m-%d') }}\n\nReasoning: {{ reasoning_effort }}"
           "<|end|><|start|>user<|message|>{{ messages[0].content }}<|end|><|start|>assistant"
           "{% if false %}<|channel|>final<|message|>{% endif %}")


def test_chat_formats_of_other_families():
    assert llm.chat_format(GLM) == ("[gMASK]<sop><|user|>", "<|assistant|></think>", "<|assistant|><think>")
    prefix, suffix, think = llm.chat_format(GEMMA)
    assert prefix == "<|turn>user\n" and suffix.endswith("<|channel>thought\n<channel|>") and think is None
    prefix, suffix, _ = llm.chat_format(HARMONY)
    assert "Reasoning: low" in prefix and "2026-10-24" in prefix and suffix == "<|end|><|start|>assistant"


class Harmony(llm.ChatBackend):
    """gpt-oss's turn: an analysis message closed by <|end|>, then the final message we append the header for."""
    always_thinks = True

    def __init__(self, *replies):
        self.replies, self.vocab, self.contexts = list(replies), {}, []
        self.n_ctx, self.lock, self.max_prompt_tokens, self.think_stripped = 4096, __import__("threading").Lock(), 0, 0
        self.stop_ids = {self._id("<|return|>"), self._id("<|end|>")}
        self.think_close_id = self._id("<|end|>")
        self.close_ids = [self.think_close_id]
        self.after_think = (self._id(llm.HARMONY_FINAL),)

    def _id(self, piece):
        return self.vocab.setdefault(piece, len(self.vocab))

    def _tokenize(self, text, add_bos=False, special=True):
        return [self._id(text)]

    def _decode(self, toks, errors="ignore"):
        pieces = {i: p for p, i in self.vocab.items()}
        return "".join(pieces[t] for t in toks)

    def _stream(self, ids, params, limit, **call):
        self.contexts.append(list(ids))
        for piece in self.replies.pop(0):
            yield self._id(piece)


def test_gpt_oss_reasons_first_even_with_thinking_off():
    b = Harmony(["<|channel|>analysis<|message|>", "I am the mafioso.", "<|end|>"], ["SAY: hi", "<|return|>"])
    r = b.generate("P", 20)
    assert r["text"] == "SAY: hi" and r["thinking"] == "I am the mafioso." and not r["think_forced"]
    assert b.contexts[1][-1] == b.vocab[llm.HARMONY_FINAL]  # the answer starts after the final-message header
    cut = Harmony(["<|channel|>analysis<|message|>", "a", "b", "c"], ["SAY: hi"]).generate("P", 20, think_budget=2)
    assert cut["think_forced"] and cut["text"] == "SAY: hi"


def test_probe_calls_leave_the_game_seeds_alone():
    class Seeds(llm.ServerBackend):
        def __init__(self):
            self.seed, self.calls, self.game_slot, self.sent = 7, 0, 0, []

        def _body(self, ids, params, limit, seed, slot):
            self.sent.append((seed, slot))
            return {}

    b = Seeds()
    params = llm.SAMPLING_PRESETS["qwen"][False]
    for call in ({}, {"seed": 99, "slot": 3}, {}):
        try:
            next(b._stream([1], params, 1, **call))
        except Exception:  # no server here; the request body is all we look at
            pass
    assert [s for s, _ in b.sent] == [7 * 1_000_003 + 1, 99, 7 * 1_000_003 + 2]
    assert re.match(r"\d", str(b.sent[1][1]))


def test_game_calls_can_skip_the_prompt_cache_while_probes_keep_it():
    b = llm.ServerBackend.__new__(llm.ServerBackend)
    b.cache_game, b.game_slot = False, 0
    params = llm.SAMPLING_PRESETS["qwen"][False]
    game, probe = b._body([1], params, 1, 5, None), b._body([1], params, 1, 5, 2)
    assert (game["cache_prompt"], game["id_slot"]) == (False, 0) and (probe["cache_prompt"], probe["id_slot"]) == (True, 2)


def test_a_server_config_may_turn_the_game_prompt_cache_off(tmp_path):
    cfg = tmp_path / "c.json"
    server = {"url": "http://127.0.0.1:8080", "model": "m.gguf", "cache_prompt": False}
    cfg.write_text(json.dumps({"name": "t", "seed": 1, "server": server, "runs": [{"channel": "T", "n": 1}]}))
    assert batch.load_config(cfg)["server"]["cache_prompt"] is False
    cfg.write_text(json.dumps({"name": "t", "seed": 1, "server": {**server, "cache_prompt": "no"}, "runs": [{"channel": "T", "n": 1}]}))
    with pytest.raises(batch.ConfigError):
        batch.load_config(cfg)


def test_probes_see_the_memory_the_players_see(tmp_path):
    asked = []
    backend = llm.MockBackend(delay=0)
    real = backend.option_probs

    def option_probs(prompt, letters, seed, slot=None, sampling="repo"):
        asked.append(prompt)
        return real(prompt, letters, seed, slot, sampling)

    backend.option_probs = option_probs
    engine.play_game(backend, lambda e: None, lambda *a, **k: None, "g", 3,
                     config={"prompt": "clear", "probes": "belief"}, probe_log=tmp_path / "p.jsonl")
    assert asked and all("found dead" not in q and "only night of the game" in q for q in asked)
