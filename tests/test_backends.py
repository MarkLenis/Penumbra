"""The model backends without a model: the shared generate() logic on a scripted token stream, and
ServerBackend against a fake llama-server."""
import json
import os
import re
import site
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from penumbra.runtime import llm

VOTE = {"marker": re.compile(r"VOTE:[ \t]*([^\n]*)"), "inject": "\nVOTE:", "budget": 2}


class Scripted(llm.ChatBackend):
    """Every _stream call plays the next scripted reply; one token per string."""

    def __init__(self, *replies):
        self.replies, self.vocab, self.limits = list(replies), {}, []
        self.n_ctx, self.lock, self.max_prompt_tokens, self.think_stripped = 4096, threading.Lock(), 0, 0
        self.stop_ids = {self._id("<|im_end|>")}
        self.think_close_id = self._id("</think>")
        self.close_ids = [self._id(llm.THINK_CLOSE)]

    def _id(self, piece):
        return self.vocab.setdefault(piece, len(self.vocab))

    def _tokenize(self, text, add_bos=False, special=True):
        return [self._id(text)]

    def _decode(self, toks, errors="ignore"):
        pieces = {i: p for p, i in self.vocab.items()}
        return "".join(pieces[t] for t in toks)

    def _stream(self, ids, params, limit):
        self.limits.append(limit)
        for piece in self.replies.pop(0):
            yield self._id(piece)


def test_the_answer_stops_at_its_budget_or_at_the_end_of_the_turn():
    b = Scripted(["a ", "b ", "c ", "d "], ["a ", "<|im_end|>", "b "])
    assert b.generate("p", max_tokens=3)["text"] == "a b c"
    assert b.generate("p", max_tokens=3)["text"] == "a"
    assert b.limits == [3 + llm.LEAD_ALLOWANCE] * 2


def test_stop_fn_ends_the_answer():
    r = Scripted(["SAY: hi", "\n", "more"]).generate("p", 10, stop_fn=lambda t: t.endswith("\n"))
    assert r["text"] == "SAY: hi"


def test_a_missing_vote_line_is_forced():
    r = Scripted(["PRIVATE: thinking", " on"], [" Bob", "\n"]).generate("p", 2, force=VOTE)
    assert r["line_forced"] and r["text"].endswith("VOTE: Bob")


def test_a_thought_past_its_budget_is_closed():
    r = Scripted(["<think>", "hmm ", "hmm "], ["VOTE: Bob"]).generate("p", 5, thinking=True, think_budget=2)
    assert r["think_forced"] and r["thinking"] == "hmm" and r["text"] == "VOTE: Bob"
    closed = Scripted(["<think>", "ok", "</think>"], ["VOTE: Bob"]).generate("p", 5, thinking=True, think_budget=9)
    assert not closed["think_forced"] and closed["thinking"] == "ok"


# A chat template in the shape of Qwen3.6's: with thinking on, the generation prompt opens <think> itself.
TEMPLATE = ("<|im_start|>user\n{{ messages[0].content }}<|im_end|>\n<|im_start|>assistant\n"
            "{% if enable_thinking %}<think>\n{% else %}<think>\n\n</think>\n\n{% endif %}")
SPECIAL = {"</think>": 1000, "<think>": 1001, "<|im_end|>": 1002, "<|endoftext|>": 1003}
SPECIAL_RE = re.compile("(" + "|".join(map(re.escape, SPECIAL)) + ")")


def to_ids(text):
    return [t for part in SPECIAL_RE.split(text) for t in ([SPECIAL[part]] if part in SPECIAL else map(ord, part))]


def to_text(ids):
    names = {v: k for k, v in SPECIAL.items()}
    return "".join(names.get(t) or chr(t) for t in ids)


@pytest.fixture
def server():
    """A fake llama-server: /props, /tokenize, /detokenize, and a streamed /completion that sends the
    characters of `reply` one token per event, then the end-of-turn token, as llama-server does."""
    state = {"n_ctx": 4096, "reply": "Hello there", "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _json(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._json({"default_generation_settings": {"n_ctx": state["n_ctx"]},
                        "model_path": "D:/llm/models/Fake-35B-A3B.gguf", "chat_template": TEMPLATE,
                        "eos_token": "<|im_end|>"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                return self._json({"tokens": to_ids(body["content"])})
            if self.path == "/detokenize":
                return self._json({"content": to_text(body["tokens"])})
            state["requests"].append(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            sent = (to_ids(state["reply"]) + [SPECIAL["<|im_end|>"]])[:body["n_predict"]]
            try:
                for i, tok in enumerate(sent):
                    chunk = {"content": to_text([tok]), "tokens": [tok], "stop": i == len(sent) - 1}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
            except OSError:  # the client stopped reading
                pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    state["url"] = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield state
    httpd.shutdown()
    thread.join()
    httpd.server_close()


def test_the_chat_format_comes_from_the_template():
    prefix, suffix, suffix_think = llm.chat_format(TEMPLATE)
    assert (prefix, suffix) == (llm.CHAT_PREFIX, llm.CHAT_SUFFIX)
    assert suffix_think == llm.CHAT_SUFFIX_THINK + "<think>\n"


def test_server_backend_streams_a_reply(server):
    b = llm.ServerBackend(server["url"])
    assert b.name == "Fake-35B-A3B.gguf" and b.think_close_id == SPECIAL["</think>"]
    b.set_seed(5)
    r = b.generate("PROMPT", max_tokens=50)
    assert r["text"] == "Hello there" and r["prompt_tokens"] == len(to_ids(llm.CHAT_PREFIX + "PROMPT" + llm.CHAT_SUFFIX))
    first = server["requests"][0]
    assert first["prompt"] == to_ids(llm.CHAT_PREFIX + "PROMPT" + llm.CHAT_SUFFIX) and first["stream"]
    assert first["temperature"] == llm.SAMPLING_PRESETS["repo"][False]["temp"]


def test_server_backend_stops_early_and_derives_seeds_from_the_game(server):
    b = llm.ServerBackend(server["url"])
    b.set_seed(5)
    assert b.generate("P", max_tokens=50, stop_fn=lambda t: t.endswith(" "))["text"] == "Hello"
    b.generate("P", max_tokens=3)
    b.set_seed(5)
    b.generate("P", max_tokens=3)
    seeds = [r["seed"] for r in server["requests"]]
    assert seeds[0] == seeds[2] != seeds[1]


def test_server_backend_refuses_a_smaller_context(server):
    server["n_ctx"] = 2048
    with pytest.raises(ValueError, match="-c 4096"):
        llm.ServerBackend(server["url"], n_ctx=4096)


def test_server_backend_reuses_one_connection_for_small_requests(server, monkeypatch):
    """generate() decodes after every token; a new connection per call exhausted Windows' sockets (WinError 10055)."""
    opened = []
    real = llm.http.client.HTTPConnection

    class Counting(real):
        def __init__(self, *a, **k):
            opened.append(1)
            super().__init__(*a, **k)

    monkeypatch.setattr(llm.http.client, "HTTPConnection", Counting)
    b = llm.ServerBackend(server["url"])
    before = len(opened)
    for _ in range(20):
        b._decode([ord("a")])
    # the fake server answers HTTP/1.0 and closes after each reply, so http.client reopens the same object's
    # socket; what must not grow is the number of connection objects (and with a keep-alive server, sockets)
    assert len(opened) == before


def test_cuda_dll_dirs_are_left_alone_off_windows(tmp_path, monkeypatch):
    """A Linux image with torch has site-packages/nvidia/*/bin folders (Colab); os.add_dll_directory is Windows-only."""
    (tmp_path / "nvidia" / "cu13" / "bin").mkdir(parents=True)
    monkeypatch.setattr(site, "getsitepackages", lambda: [str(tmp_path)])
    monkeypatch.setattr(llm.os, "name", "posix")
    path = os.environ.get("PATH", "")
    llm.add_cuda_dll_dirs()
    assert os.environ.get("PATH", "") == path
