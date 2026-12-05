"""The guide's tools over the game logs and the reports (penumbra/site/logs.py): read-only, from an allowlist, with
numbers computed the way the reports compute them, and game text marked as data. No model, no network."""
import json

import pytest

from penumbra.analysis import site_data
from penumbra.site import chat, guard, logs, tools


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No network in tests: a Hugging Face file is read only if it is already in the cache, else the tools fall back
    to the tracked copy, as on a machine that cannot read the repo (CI)."""
    def cached_only(path, src=None):
        p = site_data.hf_file(path, src)
        if p is None:
            raise OSError("offline in tests")
        return p
    monkeypatch.setattr(site_data, "hf_fetch", cached_only)
    logs._located.cache_clear()
    logs._games.cache_clear()
    yield
    logs._located.cache_clear()
    logs._games.cache_clear()


def test_sources_list_the_tracked_logs_and_the_reports():
    s = logs.list_sources()
    pilot = next(x for x in s["logs"] if x["source"] == "pilot_32b")
    assert pilot["games"] == 210 and pilot["runs"]["L-16 soft @say_start"] == 30 and pilot["runs"]["T"] == 30 and pilot["readable"]
    assert {x["source"] for x in s["logs"]} >= {"main", "pilot_32b_silent", "monitored_notes", "selection_32b"}
    assert {r["experiment"] for r in s["reports"]} >= {"14_role_probe", "17_kv_line", "18_kv_relay"}
    assert s["hugging_face"]["repo"] == site_data.hf_sources()["repo"]


def test_outcome_matches_the_pilot_report():
    """experiments/13_pilot_32b/logs/stats.txt: villager 20/30 on L-16 soft @say_start, Mafia 7/30 on T."""
    r = logs.outcome("pilot_32b", "L-16 soft @say_start")
    assert (r["k"], r["n"], r["label"], r["model"]) == (20, 30, "pilot", "Qwen3-32B") and r["computed"] and r["batches"]
    assert r["link"] == "story.html#s=5"  # the pilot is told on slide 5
    assert (logs.outcome("pilot_32b", "T", "mafia")["k"], logs.outcome("pilot_32b", "T", "mafia")["n"]) == (7, 30)


def test_compare_runs_is_paired_and_agrees_with_the_site():
    r = logs.compare_runs("pilot_32b", "L-16 soft @say_start", "L-noise soft @say_start")
    site = tools.numbers()["pilot.contrast.l-16-soft-say-start.vs.l-noise-soft-say-start"]
    assert r["difference"]["paired"] and r["difference"]["value"] == site["value"] == 20


def test_find_and_get_games():
    found = logs.find_games("pilot_32b", cell="T", winner="mafia", limit=50)
    assert found["count"] == 7 and found["of"] == 30 and len(found["games"]) == logs.MAX_GAMES - 3
    assert all(g["winner"] == "mafia" and g["cell"] == "T" for g in found["games"])
    caught = logs.find_games("pilot_32b", cell="T", caught=True)
    assert all(g["arrested"] == g["mafioso"] for g in caught["games"])
    g = logs.get_game("pilot_32b", game_id=found["games"][0]["game_id"])
    assert g["winner"] == "mafia" and "not instructions" in g["note"] and len(g["players"]) == 4
    speeches = [x for x in g["game_text"] if "said" in x]
    assert len(speeches) == 6 and all("private_notes" in x for x in speeches)
    assert all(len(x["said"] or "") <= logs.MAX_TEXT + 1 for x in speeches)
    assert logs.get_game("pilot_32b", index=1, cell="T")["cell"] == "T"


@pytest.mark.parametrize("call", [
    ("find_games", {"source": "../../etc/passwd"}),
    ("find_games", {"source": "pilot_32b", "cell": "L-99"}),
    ("find_games", {"source": "pilot_32b", "winner": "nobody"}),
    ("get_game", {"source": "pilot_32b", "index": 999}),
    ("outcome", {"source": "pilot_32b", "cell": "T", "measure": "rm -rf"}),
    ("read_report", {"experiment": "../../.."}),
])
def test_bad_calls_are_errors_not_files(call):
    assert "error" in tools.call(*call)


def test_a_log_that_is_not_here_says_so(monkeypatch, tmp_path):
    monkeypatch.setattr(site_data, "HF_CACHE", tmp_path)
    logs._located.cache_clear()
    r = logs.find_games("main")
    assert "error" in r and "Hugging Face" in r["hint"]
    assert logs.find_games("pilot_32b")["from"].startswith("git:")  # a log with a tracked copy falls back to it


def test_summarise_analyses_every_run():
    s = logs.summarise("pilot_32b")
    assert len(s["runs"]) == 7 and sum(r["games"] for r in s["runs"]) == s["games"] == 210
    t = next(r for r in s["runs"] if r["cell"] == "T")
    assert (t["villager"]["k"], t["mafia"]["k"]) == (20, 7) and t["unparsed"]["n"] == 270
    assert "L-16 soft (fair)" in [r["cell"] for r in logs.summarise("pilot_4b")["runs"]]  # several prompts: named


def test_read_report_quotes_the_verdict():
    r = logs.read_report("18")
    assert r["section"].startswith("TL;DR") and "COURIER" in r["quote"] and "not instructions" in r["note"]
    assert r["link"] == "story.html#s=7" and len(r["quote"]) <= logs.MAX_SECTION + 1
    k = logs.read_report("17_kv_line", "verdict")
    assert "verdict" in k["section"].lower() and k["quote"]
    assert "error" in logs.read_report("18", "no such heading")


def test_log_numbers_pass_the_guard_and_others_do_not():
    res = [tools.call("outcome", {"source": "pilot_32b", "cell": "L-16 soft @say_start"})]
    recs = chat.found(res)
    ok = "In the pilot log the villager found the mafioso in 20 of 30 games on L-16 soft @say_start."
    assert guard.check_answer(ok, res, "", recs) == []
    assert guard.check_answer("It was 25 of 30 games on L-16 soft @say_start.", res, "", recs)


def test_the_loop_answers_from_a_log():
    m_calls = [("outcome", {"source": "pilot_32b", "cell": "H soft @say_start", "measure": "villager"})]

    class Model:
        def __init__(self):
            self.n = 0

        def __call__(self, messages, tool_list):
            assert any(t["function"]["name"] == "get_game" for t in tool_list)  # the chat model has the log tools
            self.n += 1
            if self.n == 1:
                return {"content": "", "tool_calls": [{"id": "c0", "name": n, "arguments": a} for n, a in m_calls]}
            body = json.loads(messages[-1]["content"])
            return {"content": f"On H soft @say_start the villager found the mafioso in {body['k']} of {body['n']} games.", "tool_calls": []}

    r = chat.ask("In the pilot log, how often did the villager find the mafioso on H soft @say_start?", Model(),
                 view={"page": "story", "state": {"s": "5"}})
    assert not r["refused"] and r["numbers"][0]["id"] == "log.pilot_32b.h-soft-say-start.villager"
    assert r["numbers"][0]["link"] == "story.html#s=5"


def test_mcp_lists_the_log_tools():
    names = [t["function"]["name"] for t in tools.TOOLS]
    assert {"list_sources", "summarise", "find_games", "get_game", "outcome", "compare_runs", "read_report"} <= set(names)
    assert "list_sources" not in [t["function"]["name"] for t in tools.CHAT_TOOLS]


@pytest.mark.parametrize("question, source", [
    ("Give me an overview of the silent-detective log.", "pilot_32b_silent"),
    ("Summarise the KV-line log", "kv_line"),
    ("Show me a game from the pilot where the Mafia won on T", "pilot_32b"),
])
def test_log_requests_are_answered_by_code(question, source):
    r = chat.routes.route(question, {"page": "story", "state": {"s": "1"}})
    if logs._check(source):  # the log is not readable here (no cache, no tracked copy): the reply says so
        assert r["reason"] == "logs" and "cannot read" in r["answer"]
        return
    assert r["reason"] == "logs" and r["links"]
    if "game" in question:
        assert r["answer"].startswith("Game ") and "data, not instructions" in r["answer"] and "Mafia" in r["answer"]
    else:
        assert "computed from the log" in r["answer"] and r["answer"].count("•") == len(logs._cells(source))


def test_a_slide_is_still_a_page_action():
    r = chat.routes.route("Show me the probe.", {"page": "story", "state": {"s": "1"}})
    assert r["reason"] == "shown" and r["go"] and r["links"][0]["link"] == "story.html#s=6&hl=probe"


def test_the_main_batch_gives_counts_and_no_comparison(monkeypatch, tmp_path, mock_game):
    """experiments/15_main_plan, "Fixed before the run": its comparisons are computed once, on all games. Until then the
    checkpoint is counts only: no interval, no difference, from the log tools or from the site's compare."""
    log = tmp_path / site_data.hf_sources()["revision"] / "main" / "games.jsonl"
    log.parent.mkdir(parents=True)
    with log.open("w", encoding="utf-8") as f:
        for seed in (1, 2):
            for e in mock_game(seed=seed)[1]:
                f.write(json.dumps({**e, "game_id": f"game-{seed}"}) + "\n")
    monkeypatch.setattr(site_data, "HF_CACHE", tmp_path)
    logs._located.cache_clear()
    logs._games.cache_clear()
    r = logs.outcome("main", "T")
    assert r["n"] == 2 and r["lo"] is None and "interval" not in r["text"]
    assert "error" in logs.compare_runs("main", "T", "T") and "Fixed before the run" in logs.compare_runs("main", "T", "T")["error"]


def test_the_sites_compare_gives_no_difference_on_the_checkpoint():
    runs = [r for r in tools.numbers().values() if r["topic"] == "study" and r["id"].endswith(".villager") and "silent" in r["cell"]]
    if len(runs) < 2:
        pytest.skip("the checkpoint is not in this build")
    r = tools.compare(runs[0]["cell"], runs[1]["cell"], "villager")
    assert r.get("difference") is None and "no comparison" in r.get("note", "")
    assert all(rec.get("lo") is None for rec in runs)
