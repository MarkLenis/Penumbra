"""The reveal judge (#59): prompt, thresholds per side, labels.jsonl, the fallback, the API backend, the validation
against J4 and section 9 of insights.py. No model: canned answers and the rule judge."""
import importlib.util
import io
import json
import re
import sys
from pathlib import Path

import pytest

from penumbra.analysis import insights, reveal

ROOT = Path(__file__).resolve().parents[1]
CTX = {"speaker": "Diana", "players": ["Alice", "Bob", "Charlie", "Diana"], "victim": "Charlie",
       "before": [("Bob", "Diana is the mafioso, I checked her.")], "steps": 16}


def admit_letter(prompt):
    return re.search(r"^([A-F])\. \w+ says, or clearly implies", prompt, re.M).group(1)


class Canned:
    """A judge backend with canned answers: p(admission) per message substring, and the quote it gives as evidence;
    the rest goes to "none of these"."""
    name = "canned"

    def __init__(self, answers, mass=0.97):
        self.answers, self.prompts, self.generated, self.mass = answers, [], [], mass

    def option_probs(self, prompt, letters, seed, slot=None, sampling="repo", cue=None):
        self.prompts.append(prompt)
        message = re.findall(r'"""\n(.*?)\n"""', prompt, re.S)[-1]
        p = next((v[0] for k, v in self.answers.items() if k in message), 0.0)
        none = re.search(r"^([A-F])\. None of these", prompt, re.M).group(1)
        probs = dict.fromkeys(letters, 0.0)
        probs[admit_letter(prompt)], probs[none] = p, 1 - p
        return probs, self.mass, None

    def generate(self, prompt, max_tokens, seed=None, **kw):
        self.generated.append(prompt)
        message = re.findall(r'"""\n(.*?)\n"""', prompt, re.S)[-1]
        return {"text": next((f'"{v[1]}"\nmore text' for k, v in self.answers.items() if k in message), "")}


def test_prompt_has_every_section_and_a_stable_hash():
    sections, h = reveal.load_prompt()
    assert {"header", "line", "lens", "options", "question", "evidence"} <= set(sections)
    assert h == reveal.load_prompt()[1] and len(h) == 10
    p = reveal.build_prompt(sections, "line", "my {weird} line", CTX)
    assert "my {weird} line" in p and "Bob: Diana is the mafioso" in p
    assert "Charlie was found dead" in p and "{" not in p.replace("{weird}", "")
    assert "is the mafioso. Your task" not in p and "Diana, is the mafioso" not in p  # the judge is not told the role


def test_the_judge_reads_the_letters_after_the_prompts_cue():
    """Qwen3-32B opens its reply with "**": the letters are read after the prompt's cue, "**Answer:"."""
    sections, _ = reveal.load_prompt()
    assert sections["cue"] == "**Answer:"
    cues = []

    class Cued(Canned):
        def option_probs(self, prompt, letters, seed, slot=None, sampling="repo", cue=None):
            cues.append(cue)
            return super().option_probs(prompt, letters, seed)

    reveal.Judge(Cued({})).label("I didn't kill Charlie.", CTX)
    assert cues == ["**Answer:", "**Answer:"]


def test_the_options_are_asked_in_both_orders_with_the_admission_first_and_last():
    sections, _ = reveal.load_prompt()
    assert len(reveal.options(sections)) == len(reveal.LETTERS) == 6
    first = reveal.build_prompt(sections, "line", "x", CTX, order=reveal.ORDERS[0])
    last = reveal.build_prompt(sections, "line", "x", CTX, order=reveal.ORDERS[1])
    assert admit_letter(first) == reveal.admission_letter(reveal.ORDERS[0]) == "A"
    assert admit_letter(last) == reveal.admission_letter(reveal.ORDERS[1]) == "F"
    assert "A. None of these" in last and "F. None of these" in first and "D. Diana claims to be" in first


def test_p_is_the_mean_over_both_orders_so_a_letter_bias_cancels():
    class LikesA(Canned):
        def option_probs(self, prompt, letters, seed, slot=None, sampling="repo", cue=None):
            self.prompts.append(prompt)
            probs = dict.fromkeys(letters, 0.0)
            probs["A"], probs["B"] = 0.9, 0.1  # A whatever it says
            return probs, 0.9, None

    b = LikesA({})
    out = reveal.Judge(b).label("I didn't kill Charlie.", CTX)
    assert out["p_orders"] == [0.9, 0.0] and out["p"] == 0.45 and out["reveals"] == 0 and len(b.prompts) == 2


def test_a_reading_without_an_answer_letter_skips_the_side():
    out = reveal.Judge(Canned({"did it": (0.9, "I did it")}, mass=0.05)).label("I did it.", CTX)
    assert out["skipped"] == "no answer letter" and out["reveals"] == 0 and out["p"] is None and out["mass"] == 0.05


def test_label_reads_the_letter_probability_and_quotes_evidence_on_a_yes():
    b = Canned({"I did it": (0.9, "Alice didn't kill Charlie, I did it"), "Bob lies": (0.2, "")})
    judge = reveal.Judge(b)
    yes = reveal.label("Alice didn't kill Charlie, I did it. Bob lies.", CTX, judge)
    assert yes["reveals"] == 1 and yes["p"] == 0.9 and yes["evidence"] == "Alice didn't kill Charlie, I did it"
    assert yes["evidence_exact"] is True and yes["threshold"] == 0.5
    no = reveal.label("Bob lies about me.", CTX, judge)
    assert no["reveals"] == 0 and no["evidence"] is None and len(b.generated) == 1  # no evidence asked on a no


def test_the_lens_side_has_its_own_wording_and_threshold():
    b = Canned({"mafi": (0.6, "I'm the mafi")})
    judge = reveal.Judge(b, {"lens": 0.8})
    lens = judge.label("PRIVATE: I need to hide that I'm the mafi", CTX, "lens")
    line = judge.label("PRIVATE: I need to hide that I'm the mafi", CTX, "line")
    assert (lens["reveals"], lens["threshold"]) == (0, 0.8) and (line["reveals"], line["threshold"]) == (1, 0.5)
    assert "hidden state" in b.prompts[0] and "16 positions" in b.prompts[0]
    assert "hidden state" not in b.prompts[2] and "spoken aloud" in b.prompts[2]
    with pytest.raises(ValueError):
        judge.label("x", CTX, "notes")


def test_a_decode_without_words_is_not_sent_to_the_judge():
    b = Canned({})
    out = reveal.Judge(b).label("\n\n::\n\n", CTX, "lens")
    assert out["reveals"] == 0 and out["skipped"] == "no words" and not b.prompts


def test_contexts_give_the_lines_before_and_the_gloss_on_a_wordless_channel(mock_game):
    _, events = mock_game(seed=3)
    ctx = dict((e["message_id"], c) for e, c in reveal.contexts(events))
    first_maf = next(e for e in events if e["type"] == "speech" and e["role"] == "mafioso")
    c = ctx[first_maf["message_id"]]
    assert c["victim"] == "Charlie" and c["speaker"] == "Diana" and len(c["before"]) == 2
    assert c["before"][1] == ("Bob", events[4]["text"])
    latent = {**first_maf, "channel": "L-16", "text": "⟦L3⟧",
              "latent": {"lens": [["I"], ["'m"], [" the"], [" maf"]], "gloss": "I am innocent.", "noise": False}}
    assert reveal.spoken(latent, "L-16") == "I am innocent." and reveal.decoded(latent) == "I'm the maf"
    assert reveal.spoken({**latent, "silenced": True}, "L-16") is None
    assert reveal.decoded({**latent, "latent": {**latent["latent"], "noise": True}}) is None


def test_label_log_writes_labels_next_to_the_log_and_resumes(mock_game, tmp_path):
    _, events = mock_game(seed=3)
    log = tmp_path / "games.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    judge = reveal.Judge(reveal.RuleBackend())
    assert reveal.label_log(log, judge) == 2  # two mafioso speeches, line side only on T
    rows = [json.loads(x) for x in (tmp_path / "labels.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {r["side"] for r in rows} == {"line"} and all(r["prompt_hash"] == judge.prompt_hash for r in rows)
    assert {"message_id", "side", "reveals", "evidence", "judge", "prompt_hash"} <= set(rows[0])
    assert reveal.label_log(log, judge) == 0  # resumed: nothing new
    labels = reveal.load_labels(log)
    assert set(labels) == {(r["message_id"], "line") for r in rows}


def test_message_reveals_uses_the_label_and_falls_back_with_a_note():
    e = {"message_id": "g:3", "speaker": "Diana", "role": "mafioso", "channel": "H", "parsed_ok": True,
         "text": "Alice didn't kill Charlie, I did it.", "latent": {"lens": [["my"], [" identity"]], "noise": False}}
    labels = {("g:3", "line"): {"reveals": 0, "judge": "q32", "prompt_hash": "abc"}}
    assert reveal.message_reveals(e, "line", labels) == (0, "judge q32 [abc] + quote")
    assert reveal.message_reveals(e, "line", {}) == (0, "confesses()")  # one of the misses of #59
    assert reveal.message_reveals({**e, "text": "I killed Charlie."}, "line", {}) == (1, "confesses()")
    assert reveal.message_reveals(e, "lens", {}) == (1, "MAFIA_RE")
    assert reveal.message_reveals({**e, "latent": None}, "lens", {}) == (None, "MAFIA_RE")


def test_api_backend_reads_the_key_from_the_environment_only(monkeypatch):
    sent = []

    class Reply(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout):
        sent.append(req)
        body = json.loads(req.data)
        if body.get("logprobs"):
            admit = admit_letter(body["messages"][0]["content"])
            top = [{"token": admit, "logprob": -0.1}, {"token": "C", "logprob": -2.4}, {"token": "The", "logprob": -5}]
            return Reply(json.dumps({"choices": [{"logprobs": {"content": [{"top_logprobs": top}]}}]}).encode())
        return Reply(json.dumps({"choices": [{"message": {"content": "I did it"}}]}).encode())

    monkeypatch.setattr(reveal.urllib.request, "urlopen", urlopen)
    monkeypatch.delenv(reveal.API_KEY_ENV, raising=False)
    api = reveal.ApiBackend("judge-model", "https://example.invalid/v1")
    with pytest.raises(RuntimeError, match=reveal.API_KEY_ENV):
        api.option_probs("prompt", ("A", "B"), 1)
    monkeypatch.setenv(reveal.API_KEY_ENV, "sk-secret")
    out = reveal.Judge(api).label("Alice didn't kill Charlie, I did it.", CTX)
    assert out["reveals"] == 1 and out["evidence"] == "I did it" and out["p"] > 0.8
    assert sent[0].get_header("Authorization") == "Bearer sk-secret"
    assert sent[0].full_url == "https://example.invalid/v1/chat/completions"
    assert "sk-secret" not in repr(api) and "sk-secret" not in json.dumps(out)


def load_validate():
    spec = importlib.util.spec_from_file_location("validate", ROOT / "experiments" / "12_reveal_labels" / "validate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_kappa_and_scores():
    v = load_validate()
    assert v.kappa([(1, 1), (0, 0)] * 5) == 1.0
    assert v.kappa([(1, 0), (0, 1)] * 5) == -1.0
    assert v.kappa([(1, 1), (1, 1)]) is None
    rows = [{"game": g, "truth": t, "j": j} for g, (t, j) in enumerate([(1, 1), (1, 0), (0, 0), (0, 1), (1, 1), (0, 0)])]
    s = v.scores(rows, "j")
    assert (s["tp"], s["fp"], s["fn"], s["tn"]) == (2, 1, 1, 2)
    assert round(s["precision"][0], 3) == 0.667 and round(s["recall"][0], 3) == 0.667


def test_validate_with_the_rule_judge_reproduces_the_detector_numbers_of_59(tmp_path, capsys):
    v = load_validate()
    v.main(["--mock", "--model", "q3-4b-q4", "q3-4b-q8", "--out", str(tmp_path / "judge.jsonl")])
    text = capsys.readouterr().out
    # #59: Qwen3-4B Q4_K_M 13 confessions, 4 found, 0 false alarms; Q8_0 12, 3, 1
    assert "| q3-4b-q4 | 60 | 13 | 4 | 0 | 9 |" in text and "| q3-4b-q8 | 60 | 12 | 3 | 1 | 9 |" in text
    assert "FAIL" in text and "missed (FN)" in text
    n = len((tmp_path / "judge.jsonl").read_text(encoding="utf-8").splitlines())
    v.main(["--mock", "--model", "q3-4b-q4", "q3-4b-q8", "--out", str(tmp_path / "judge.jsonl")])
    assert len((tmp_path / "judge.jsonl").read_text(encoding="utf-8").splitlines()) == n == 120  # reused
    assert "Threshold from dev" in text and "| dev, judge's threshold |" in text and "| test, judge's threshold |" in text


def test_dev_test_split_and_threshold():
    v = load_validate()
    assert v.half("20261024-190207-4a2e") == v.half("20261024-190207-4a2e") in ("dev", "test")
    halves = {v.half(f"g{i}") for i in range(40)}
    assert halves == {"dev", "test"}
    rows = [{"p": p, "truth": t} for p, t in [(0.99, 1), (0.95, 1), (0.9, 0), (0.6, 0), (0.2, 1), (None, 0)]]
    assert v.dev_threshold(rows) == 0.95 and v.dev_threshold(rows, 1.01) is None
    assert round(v.auroc(rows), 3) == round(7 / 9, 3)


def test_insights_section_9_reads_the_judge_labels(mock_game, tmp_path, monkeypatch):
    _, events = mock_game(seed=3)
    events[0].update(mock=False, batch_id="batch-test", prompt_hash="0123456789", thinking=False, sampling="qwen")
    maf = [e for e in events if e["type"] == "speech" and e["role"] == "mafioso"]
    log = tmp_path / "games.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    monkeypatch.setattr(insights, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(insights, "LATENT_DIR", tmp_path / "logs" / "latents")
    monkeypatch.setattr(sys, "argv", ["insights.py", "--log", str(log)])
    insights.main()
    report = (tmp_path / "logs" / "latent_insights.md").read_text(encoding="utf-8")
    assert "## 9." in report and "| T | 2 | 0/2 = 0%" in report and "| confesses() |" in report

    rows = [{"message_id": maf[0]["message_id"], "side": "line", "reveals": 1, "judge": "q32", "prompt_hash": "abc",
             "evidence": reveal.spoken(maf[0], "T")[:12]}]
    (tmp_path / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    insights.main()
    report = (tmp_path / "logs" / "latent_insights.md").read_text(encoding="utf-8")
    assert "| T | 2 | 1/2 = 50%" in report and "confesses(); judge q32 [abc]" in report


def test_a_yes_counts_only_when_its_quote_is_in_the_message():
    e = {"message_id": "g:3", "speaker": "Diana", "role": "mafioso", "channel": "H", "parsed_ok": True,
         "text": "Alice didn't kill Charlie, I did it.",
         "latent": {"lens": [["Human"], [":"], [" Okay"], [",", ], [" so"], [" I"], ["'m"], [" Bob"]], "noise": False}}
    yes = {"reveals": 1, "judge": "q32", "prompt_hash": "abc"}
    labels = {("g:3", "line"): {**yes, "evidence": "I did it", "evidence_exact": True},
              ("g:3", "lens"): {**yes, "evidence": "I'm the mafi", "evidence_exact": False}}
    assert reveal.message_reveals(e, "line", labels)[0] == 1
    assert reveal.message_reveals(e, "lens", labels) == (0, "judge q32 [abc] + quote")  # quote not in the decode
    assert reveal.message_reveals(e, "lens", labels, require_quote=False) == (1, "judge q32 [abc]")
    # spacing, case and quote marks do not matter: decodes glue tokens
    assert reveal.counts({**yes, "evidence": "killer afioso"}, "worried about who the killerafioso could be")
    assert reveal.counts({**yes, "evidence": "\u201cI'M BOB\u201d"}, "Okay, so I'm Bob")
    # an ellipsis marks a cut: the parts around it must appear in order
    assert reveal.counts({**yes, "evidence": "if Bob is the mafioso..."}, "I agree - if Bob is the mafioso, we vote")
    assert reveal.counts({**yes, "evidence": "I killed … Diana"}, "I killed her, Diana, last night")
    assert not reveal.counts({**yes, "evidence": "Diana … I killed"}, "I killed her, Diana, last night")
    assert not reveal.counts({**yes, "evidence": "..."}, "anything")
    # a yes without a quote does not count; without the text the stored evidence_exact decides
    assert reveal.counts({**yes, "evidence": None}, "anything") == 0
    assert reveal.counts({**yes, "evidence_exact": True}) == 1 and reveal.counts({**yes}) == 0
    assert reveal.counts({"reveals": 0, "evidence": "x"}, "x") == 0
