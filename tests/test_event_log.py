"""EventLog (games.jsonl) and the game list built from it, in penumbra/table/app.py."""
import json
import threading

from penumbra.table.app import EventLog, summarize


def test_missing_log_reads_empty(tmp_path):
    assert EventLog(tmp_path / "none.jsonl").read() == []


def test_append_writes_one_json_line_per_event(tmp_path):
    log = EventLog(tmp_path / "games.jsonl")
    events = [{"game_id": "g", "turn": 0, "text": "Mini-Mafia"},
              {"game_id": "g", "turn": 1, "text": "Bob said “hi” ⟦L3⟧", "latent": {"lens": [["é"]]}}]
    for ev in events:
        log.append(ev)
    lines = log.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "⟦L3⟧" in lines[1]  # written as UTF-8, not \u escapes
    assert [json.loads(line) for line in lines] == events
    assert log.read() == events


def test_append_keeps_existing_events(tmp_path):
    path = tmp_path / "games.jsonl"
    EventLog(path).append({"turn": 0})
    EventLog(path).append({"turn": 1})
    assert [e["turn"] for e in EventLog(path).read()] == [0, 1]


def test_read_skips_blank_lines(tmp_path):
    path = tmp_path / "games.jsonl"
    path.write_text('{"turn": 0}\n\n  \n{"turn": 1}\n', encoding="utf-8")
    assert [e["turn"] for e in EventLog(path).read()] == [0, 1]


def test_concurrent_appends_do_not_interleave(tmp_path):
    log = EventLog(tmp_path / "games.jsonl")
    text = "x" * 5000

    def write(i):
        for j in range(50):
            log.append({"writer": i, "n": j, "text": text})

    threads = [threading.Thread(target=write, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    events = log.read()
    assert len(events) == 200
    assert all(e["text"] == text for e in events)


def test_summarize():
    events = [
        {"game_id": "a", "type": "start", "ts": 1.0, "channel": "T", "mock": True, "batch_id": "b1",
         "game_index": 1, "batch_size": 2, "prompt": "fair", "thinking": False, "parsed_ok": None},
        {"game_id": "a", "type": "speech", "parsed_ok": False},
        {"game_id": "a", "type": "vote", "parsed_ok": True},
        {"game_id": "a", "type": "result", "winner": "town", "arrested": "Bob", "parsed_ok": None},
        # an older game: no prompt or thinking fields, and it never finished
        {"game_id": "b", "type": "start", "ts": 2.0, "channel": "T", "parsed_ok": None},
        {"game_id": "b", "type": "speech", "parsed_ok": False},
        {"game_id": "b", "type": "speech", "parsed_ok": False},
    ]
    b, a = summarize(events)  # newest first
    assert a == {"game_id": "a", "events": 4, "malformed": 1, "winner": "town", "done": True, "ts": 1.0,
                 "batch_id": "b1", "game_index": 1, "batch_size": 2, "mock": True, "channel": "T",
                 "prompt": "fair", "thinking": False, "arrested": "Bob"}
    assert (b["game_id"], b["events"], b["malformed"], b["done"], b["winner"]) == ("b", 3, 2, False, None)
    assert b["prompt"] == "repo"  # default for older events (docs/log_format.md)
