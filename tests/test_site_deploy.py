"""The guide on Azure (deploy/guide/, docs/azure_deploy_plan.md): AzureModel's request and reply, the client's address
behind the proxy, the daily cap, a content-filter refusal and the entry point. No network: urlopen is patched."""
import importlib.util
import io
import json
import urllib.error
from pathlib import Path

import pytest

from penumbra.site import chat

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "Why might the mafioso's latent message give its role away?"


class Reply:
    def __init__(self, body):
        self.body = io.BytesIO(json.dumps(body).encode())

    def read(self, *a):
        return self.body.read(*a)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def completion(content="", calls=()):
    return {"choices": [{"message": {"content": content, "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}} for i, (n, a) in enumerate(calls)]}}]}


def test_azure_model_request_and_reply(monkeypatch):
    sent = []

    def urlopen(req, timeout=None):
        sent.append(req)
        return Reply(completion("<think>hidden</think> The answer.", [("find_numbers", '{"query": "H"}'), ("show", "not json")]))

    monkeypatch.setattr(chat.urllib.request, "urlopen", urlopen)
    m = chat.AzureModel("https://res.openai.azure.com/", "k-123", "gpt-dep")
    out = m([{"role": "user", "content": "hi"}], [{"type": "function"}])
    req = sent[0]
    body = json.loads(req.data)
    assert req.full_url == "https://res.openai.azure.com/openai/v1/chat/completions"
    assert req.get_header("Api-key") == "k-123" and m.name == "gpt-dep"
    assert body["model"] == "gpt-dep" and body["max_tokens"] == chat.MAX_TOKENS and body["tools"] == [{"type": "function"}]
    assert "chat_template_kwargs" not in body
    assert out["content"] == "The answer."
    assert out["tool_calls"] == [{"id": "c0", "name": "find_numbers", "arguments": {"query": "H"}},
                                 {"id": "c1", "name": "show", "arguments": None}]


def test_the_rate_limit_counts_the_client_behind_the_proxy():
    client = chat.create_app(chat.MockModel()).test_client()

    def post(addr):
        return client.post("/ask", json={"question": ""}, headers={"X-Forwarded-For": addr}).status_code

    first = [post("203.0.113.1") for _ in range(chat.PER_MINUTE + 1)]
    assert first[: chat.PER_MINUTE] == [200] * chat.PER_MINUTE and first[-1] == 429
    assert post("203.0.113.2") == 200  # another reader behind the same ingress


def test_the_daily_cap():
    client = chat.create_app(chat.MockModel(), daily_cap=3).test_client()
    codes = [client.post("/ask", json={"question": ""}, headers={"X-Forwarded-For": f"198.51.100.{i}"}) for i in range(5)]
    assert [r.status_code for r in codes] == [200, 200, 200, 503, 503]
    assert codes[-1].json["reason"] == "unavailable"


def test_a_content_filter_refusal_is_unavailable(monkeypatch):
    def urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 400, "content_filter", {}, io.BytesIO(b'{"error": {"code": "content_filter"}}'))

    monkeypatch.setattr(chat.urllib.request, "urlopen", urlopen)
    client = chat.create_app(chat.AzureModel("https://res.openai.azure.com", "k", "d")).test_client()
    r = client.post("/ask", json={"question": QUESTION})
    assert r.status_code == 503 and r.json["reason"] == "unavailable"


def load_serve():
    spec = importlib.util.spec_from_file_location("serve", ROOT / "deploy" / "guide" / "serve.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_serve_with_the_mock_answers_health(monkeypatch):
    serve = load_serve()  # importing reads nothing
    monkeypatch.setenv("GUIDE_MOCK", "1")
    monkeypatch.setenv("GUIDE_ORIGINS", "https://site.example/, https://other.example")
    client = serve.app.test_client()
    h = client.get("/health").json
    assert h["ok"] and h["model"] == chat.MockModel.name
    r = client.post("/ask", json={"question": ""}, headers={"Origin": "https://site.example"})
    assert r.headers["Access-Control-Allow-Origin"] == "https://site.example"


def test_serve_needs_the_azure_settings():
    serve = load_serve()
    with pytest.raises(SystemExit):
        serve.build({})
    app = serve.build({"AZURE_OPENAI_ENDPOINT": "https://r.openai.azure.com", "AZURE_OPENAI_API_KEY": "k",
                       "AZURE_OPENAI_DEPLOYMENT": "dep", "GUIDE_DAILY_CAP": "0"})
    assert app.test_client().get("/health").json["model"] == "dep"


@pytest.mark.parametrize("page", ["umbra-app", "umbra-lab", "umbra-audit", "umbra-app.html"])
def test_the_guide_offers_no_page_of_the_local_umbra(page):
    from penumbra.site import tools
    assert "error" in tools.show(page)
    assert not any(p.startswith("umbra-") for p in tools.PAGES)
