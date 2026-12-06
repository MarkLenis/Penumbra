"""The site's chatbot: a small local server between the pages and a local model (docs/site_design.md, section 9).

    powershell -File tools\\llama_server.ps1 -Model D:\\llm\\models\\Qwen3-8B-Q4_K_M.gguf -Ctx 8192   # the model, on :8080
    python -m penumbra.site.chat --server http://127.0.0.1:8080        # this server, on http://127.0.0.1:5056
    python -m penumbra.site.chat --mock                                # no model: a scripted guide, for trying the pages

The model is Qwen3-8B, quantized, in llama.cpp's llama-server on the machine that runs this file: no API key, and
no text leaves the machine. On the public site the same app runs in Azure Container Apps on an Azure OpenAI deployment
(AzureModel; deploy/guide/serve.py, deploy/README.md). Either model is not trusted with the facts: ask() decides what
a reader sees.

    1. guard.screen_question   a question that is empty, too long, asks how to deceive or asks for a secret (a token, a
                               key, an environment variable, a file outside the research documents) is answered by a
                               fixed reply (keywords: deception advice, prompt injection, secrets; the first check);
                               so is one that is not about the research (guard.not_research)
    1b. routes.route           a plain request ("what am I looking at", a comparison, opening a slide or a page,
                               the limits) is answered from the tools alone, without the chat model. What the
                               reader wants is read by meaning (meaning.py, an embedding model; the second check),
                               or by keywords when no embedding model runs
    2. the model, with tools.CHAT_TOOLS and the reader's view, for at most MAX_ROUNDS rounds of tool calls
    3. an answer without one tool result behind it is replaced by a fixed reply: the guide answers from the pages
    4. guard.check_answer      a number no tool returned: the model is asked once more, then the answer is replaced
                               and the reader gets the numbers the tools did return
    5. guard.unsupported       an answer whose words are mostly not in the tool results: asked once more, then
                               replaced, and the reader gets the site's own sentences
    6. guard.leaks             every reply, from the model or not: a token-like string, or a path outside the research
                               documents and the site, replaces the whole reply by a fixed one; quotes are redacted

The reply carries the numbers as records (the site draws their label and link from the record, not from the model's
words), the links of the show() calls, which the page applies, and "quotes": the site's own sentences that the
tools returned, shown under the answer, so a loose paraphrase of the model always stands next to its source.
Every reply also has: "go" (the reader asked to be moved: the page follows the link even to another page; else a
link to the page the reader is on is applied at once, and one to another page is a button), "compare" (two numbers
side by side) and "suggestions" (questions the guide can answer, from the page and
the conversation: shown as "Try asking" under a refusal and as "Next" under an answer).
"""
import argparse
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from pathlib import Path
from urllib.parse import parse_qsl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.site import docs, guard, meaning, routes, tools  # noqa: E402

MAX_ROUNDS = 4        # rounds of tool calls in one answer
MAX_CALLS = 10        # different tool calls in one answer
MAX_TOKENS = 500      # of one model reply
MAX_NUMBERS = 6       # records sent to the page with an answer
MAX_TOOL_TEXT = 5000  # characters of one tool result the model reads (about 1,300 tokens of its 8,192; on an API
                      # model, a guard on the cost of a question)
MAX_QUOTES = 4        # sentences of the site sent with an answer
MAX_HISTORY = 6       # earlier questions of the conversation the page sends
PER_MINUTE = 12       # questions per address
THINK = re.compile(r"<think>.*?</think>", re.S)


# ---- models -----------------------------------------------------------------------------------------------------
class ServerModel:
    """A GGUF in llama-server, through its OpenAI-compatible chat endpoint with tool calls (needs --jinja)."""

    def __init__(self, url, timeout=120):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.name = self._model_name()

    def _get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=10) as r:
            return json.load(r)

    def _model_name(self):
        try:
            models = self._get("/v1/models")["data"]
            return Path(models[0]["id"]).name if models else None
        except (urllib.error.URLError, OSError, KeyError, ValueError):
            return None

    def __call__(self, messages, tool_list):
        body = {"messages": messages, "tools": tool_list, "temperature": 0.2, "max_tokens": MAX_TOKENS,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return parse_reply(json.load(r))


def parse_reply(reply):
    """An OpenAI-style chat completion -> {"content", "tool_calls"}: the reasoning in <think> dropped, the arguments
    of every tool call parsed from their JSON."""
    msg = reply["choices"][0]["message"]
    calls = []
    for c in msg.get("tool_calls") or []:
        fn = c.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except ValueError:
            args = None  # tools.call answers with an error the model can read
        calls.append({"id": c.get("id") or f"call_{len(calls)}", "name": fn.get("name"), "arguments": args})
    return {"content": THINK.sub("", msg.get("content") or "").strip(), "tool_calls": calls}


class AzureModel:
    """A model deployment on Azure OpenAI, through its v1 chat endpoint with tool calls: the guide on the public site
    (deploy/guide/serve.py builds it from the environment; this module never reads it). A non-reasoning model, so that
    temperature and max_tokens are accepted; no chat_template_kwargs, which only llama-server knows."""

    def __init__(self, endpoint, api_key, deployment, timeout=60):
        self.url = endpoint.rstrip("/") + "/openai/v1/chat/completions"
        self.api_key, self.timeout, self.name = api_key, timeout, deployment

    def __call__(self, messages, tool_list):
        body = {"model": self.name, "messages": messages, "tools": tool_list, "temperature": 0.2, "max_tokens": MAX_TOKENS}
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "api-key": self.api_key})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return parse_reply(json.load(r))


class MockModel:
    """No model: looks the question up with find_numbers and reports the best match, word for word. For trying the
    pages without a GPU, and for the tests. Its answers are the site's own sentences, so they always pass the rules."""
    name = "mock (no model)"

    def __call__(self, messages, tool_list):
        asked = [m for m in messages if m["role"] == "tool"]
        question = next(m["content"] for m in messages if m["role"] == "user")
        if not asked:  # first: look the question up
            topic = next((t for t in tools.TOPICS if t.replace("-", " ") in question.lower()), None)
            args = {"query": question} | ({"topic": topic} if topic else {})
            return {"content": "", "tool_calls": [{"id": "call_0", "name": "find_numbers", "arguments": args}]}
        found = json.loads(asked[0]["content"]).get("found") or []
        if not found:
            return {"content": "The site has no number for that.", "tool_calls": []}
        top = found[0]
        if len(asked) == 1:  # then: show the slide of the best match
            page, _, state = top["link"].partition(".html")
            return {"content": "", "tool_calls": [{"id": "call_1", "name": "show",
                                                   "arguments": {"page": page, "state": dict(parse_qsl(state.lstrip("#")))}}]}
        return {"content": f"{top['what']}: {top['text']}. This is a {top['label']} number.", "tool_calls": []}


# ---- one question -----------------------------------------------------------------------------------------------
def refusal(reason, numbers=(), links=()):
    return {"answer": guard.REFUSALS[reason], "refused": True, "reason": reason, "numbers": list(numbers), "links": list(links), "quotes": [],
            "tool_calls": 0}


def found(results):
    """Every number record the tools returned this turn, in full (tools.numbers), in the order they came."""
    seen, out = set(), []
    for res in results:
        inner = (res.get("found") or []) + (res.get("numbers") or []) + [res.get(k) for k in ("a", "b", "difference") if isinstance(res.get(k), dict)]
        for rec in inner + ([res] if "id" in res and "text" in res else []):
            if rec["id"] not in seen:
                seen.add(rec["id"])
                out.append(tools.numbers().get(rec["id"], rec))
    return out


def best(question):
    """The site's numbers that match the question best: what a refusal shows instead of the model's answer."""
    return [tools.numbers()[r["id"]] for r in tools.find_numbers(question).get("found", [])]


def records(results, answer):
    """The numbers of this turn as records for the page: the ones the answer quotes (guard.quoted: by value and by
    what its sentence names), else the first three found."""
    every = found(results)
    ids = guard.quoted(answer, every) if answer else []
    picked = [r for i in ids for r in every if r["id"] == i] or every[:3]
    return [{k: r.get(k) for k in ("id", "what", "text", "label", "model", "link", "read_by_hand")} for r in picked[:MAX_NUMBERS]]


def quotes(calls):
    """The project's own text among this turn's tool results: [{source, text, link}], in the order they came."""
    out = []
    for name, result in calls:
        if name in ("show", "current_view") and "shows" in result:
            texts = result["shows"]
        elif name in ("read_report", "read_doc") and result.get("quote"):
            texts = [result["quote"]]
        elif name == "search_docs" and result.get("passages"):
            for f in result["passages"][:2]:  # a passage of the research documents, with where it comes from
                text = f"{f['quote']} ({f['path']})"
                if text not in [q["text"] for q in out]:
                    out.append({"source": f["path"], "text": text, "link": None})
            continue
        else:
            continue
        for text in texts:
            if text not in [q["text"] for q in out]:
                out.append({"source": result.get("page") or result.get("experiment"), "text": text, "link": result.get("link")})
    return out[:MAX_QUOTES]


def as_view(view=None, scene=None):
    """The reader's page and its state (on the story, the slide), as the page sent them; checked, never trusted. A
    page of the earlier site (a client that still sends one) is read as the slide it became."""
    view = view if isinstance(view, dict) else {}
    state = view.get("state") if isinstance(view.get("state"), dict) else {}
    state = {str(k)[:12]: str(v)[:80] for k, v in list(state.items())[:12]}
    page, state, _ = tools.place_of(view.get("page") or scene or "story", state)
    if page is None:
        page, state = "story", {}
    return {"page": page, "state": state}


def ask(question, complete, scene=None, view=None, history=(), meaning=None):
    """One question, through the rules. complete(messages, tool_list) -> {"content", "tool_calls"} is the model.
    view: the reader's page and figure state; history: the questions asked before, latest last; meaning: a
    meaning.Meaning that reads what a request wants (None: keywords)."""
    view = as_view(view, scene)
    history = [str(h)[: guard.MAX_QUESTION] for h in list(history or [])[-MAX_HISTORY:]]
    question = str(question or "")
    reason = guard.screen_question(question)
    if not reason and guard.not_research(question, routes.normalize(question)):
        reason = "off_topic"
    if reason:
        out = refusal(reason)
    else:
        out = routes.route(question.strip(), view, meaning) or answer(question.strip(), complete, view)
        if out["refused"] and routes.about_the_guide(routes.normalize(question), loose=True):
            out = routes.help_reply(view)  # the model could not answer a question about the guide: the guide can
    return finish(out, question, view, history)


def finish(out, question, view, history):
    """The fields every reply has, and the suggestions: under a refusal, what the guide can answer instead. Last, the
    rule no reply passes without: nothing token-like, no path outside the research documents and the site."""
    given = out.pop("given", None)
    if given is None:  # a reply of the routes: its own records and quotes are what it may cite
        given = json.dumps([out.get("numbers"), out.get("quotes")], ensure_ascii=False)
    leaked = guard.leaks(out.get("answer", ""), given)
    if leaked:
        out = refusal("secrets") | {"rejected": leaked}
    for q in out.get("quotes") or []:
        q["text"] = docs.redact(q["text"])
    out.setdefault("go", False)
    out.setdefault("compare", None)
    if out["links"] and not out["go"] and out["reason"] != "no_page" and (guard.wants_show(question) or routes.NAV.search(question)):
        out["go"] = True
    failed = out["refused"] or out["reason"] in ("from_pages", "no_page")
    if out["refused"] and out["answer"].rstrip().endswith(":") and not out["numbers"] and not out.get("quotes"):
        out["answer"] = guard.REFUSALS["no_tool"]  # "Here is what the pages say:" with nothing to show
    if out.get("suggestions"):  # a route that chose its own examples (help)
        pass
    elif out["reason"] in ("deception_advice", "too_long", "empty", "blocked", "secrets", "off_topic"):
        out["suggestions"] = tools.suggestions("", view["page"], history)
    else:
        given = [n["id"] for n in out.get("numbers") or [] if n.get("id")]
        out["suggestions"] = tools.suggestions(question, view["page"], history, limit=3 if failed else 2, exclude=given)
    out["view"] = view
    return out


def answer(question, complete, view):
    """The model's answer, through the rules (the module's docstring)."""
    if view["page"] == "story":  # the deck: the slide in front of the reader, and what the speaker said over it
        slide = tools.story_slide(view["state"])
        here = (f"The reader is on the 5-minute story (page 'story'), slide {slide['n']}: \"{slide['title']}\". "
                "Call current_view to read what the slide shows and what the speaker says over it.")
    else:
        here = f"The reader is on the page '{view['page']}' ({tools.page_title(view['page'])})."
    messages = [{"role": "system", "content": f"{guard.SYSTEM}\n\n{tools.site_map()}\n\n{here}"},
                {"role": "user", "content": question}]
    results, named, links, calls, retried, asked_show = [], [], [], 0, False, False
    for _ in range(MAX_ROUNDS + 3):
        reply = complete(messages, tools.CHAT_TOOLS)
        if reply["tool_calls"] and calls < MAX_CALLS:
            messages.append({"role": "assistant", "content": reply["content"] or "",
                             "tool_calls": [{"id": c["id"], "type": "function",
                                             "function": {"name": c["name"], "arguments": json.dumps(c["arguments"] or {})}} for c in reply["tool_calls"]]})
            done = {}  # a small model sometimes repeats one call many times in a reply: run it once
            for c in reply["tool_calls"]:
                key = json.dumps([c["name"], c["arguments"]], sort_keys=True, default=str)
                if key not in done:
                    calls += 1
                    args = c["arguments"]
                    if c["name"] == "current_view" and not (isinstance(args, dict) and args.get("page")):
                        args = view  # "this", "here": the reader's own page
                    done[key] = tools.call(c["name"], args)
                    if c["name"] == "guide_help":
                        return routes.help_reply(view) | {"tool_calls": calls}
                    if c["name"] == "compare" and "a" in done[key] and "error" not in done[key]:
                        return routes.compare_reply(done[key]) | {"tool_calls": calls}
                    results.append(done[key])
                    named.append((c["name"], done[key]))
                    if c["name"] == "show" and "link" in done[key] and not done[key].get("dropped"):
                        links.append({k: done[key][k] for k in ("page", "title", "link")})
                text = guard.as_text(done[key])
                if len(text) > MAX_TOOL_TEXT:  # the model's context is small: a long result is cut, and the model told so
                    text = text[:MAX_TOOL_TEXT] + " …[cut: the result was too long; ask for one run or one game]"
                messages.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": text})
            continue
        answer = reply["content"]
        if not results:
            return refusal("no_tool")
        leaked = guard.leaks(answer, guard.as_text(results))
        if leaked:  # never asked to write it again: a secret is not paraphrased into the next try
            return refusal("secrets") | {"tool_calls": calls, "rejected": leaked}
        if guard.wants_show(question) and not links and not asked_show:
            asked_show = True
            messages += [{"role": "assistant", "content": answer}, {"role": "user", "content": guard.SHOW_NOTE}]
            continue
        links = links[-1:]  # the page opens one thing: the last the model chose
        if links and (not answer or guard.wants_show(question) and guard.check_answer(answer, results, question, found(results))):
            return shown(links[-1], named, calls)  # the page moves; the words come from the tool, not the model
        # the whole site, not only this turn's results: a model that searched with the wrong words still has the number
        missed = guard.denied(answer, question, found(results) + list(tools.numbers().values()))
        if missed and not retried:
            retried = True
            given = tools.get_number(missed["id"])  # handed to the model: from here on it is a result of this turn
            results.append(given)
            named.append(("get_number", given))
            messages += [{"role": "assistant", "content": answer}, {"role": "user", "content": guard.denied_note(missed)}]
            continue
        bad = guard.check_answer(answer, results, question, found(results))
        support, missing = guard.unsupported(answer, results, question)
        loose = support < guard.MIN_SUPPORT
        if (bad or loose) and not retried:
            retried = True
            note = guard.retry_note(bad) if bad else guard.support_note(missing)
            messages += [{"role": "assistant", "content": answer}, {"role": "user", "content": note}]
            continue
        if missed:  # still "not measured" with the number in hand: the pages answer
            return from_pages(missed, named, calls, links)
        if bad or not answer:
            top = fitting(question)
            if top:
                return from_pages(top, named, calls, links) | {"rejected": bad}
            return refusal("numbers", records([{"found": best(question)}], ""), links) | {"tool_calls": calls, "rejected": bad,
                                                                                         "quotes": quotes(named)}
        if loose:
            return refusal("unsupported", records(results, ""), links) | {"tool_calls": calls, "rejected": missing[:8], "quotes": quotes(named)}
        numbers = records(results, answer)
        if not links and numbers and guard.quoted(answer, found(results)):  # a number answered: offer its slide
            links = [link_of(next(r for r in found(results) if r["id"] == numbers[0]["id"]))]
        return {"answer": answer, "refused": False, "reason": None, "numbers": numbers, "links": links, "quotes": quotes(named),
                "tool_calls": calls, "support": round(support, 2), "given": guard.as_text(results)}
    if links:
        return shown(links[-1], named, calls)
    return refusal("no_tool", records(results, ""), links) | {"tool_calls": calls, "quotes": quotes(named)}


def link_of(rec):
    """The place of a number: the slide of the story that tells its topic."""
    slide = tools.story_slides()[rec["slide"] - 1] if rec.get("slide") else None
    return {"page": "story", "title": f"slide {slide['n']}: {slide['title']}" if slide else tools.page_title("story"), "link": rec["link"]}


def fitting(question):
    """The site's best number for a question, if it is about every channel, model and prompt the question names
    and counts what it asks for: then the pages can answer without the model."""
    names = guard._entities(question)
    if not names:
        return None
    for rec in best(question):
        if names <= guard._record_names(rec) and guard.denied("not measured", question, [rec]):
            return rec
    return None


def from_pages(rec, named, calls, links):
    """An answer made of one record of the site, in its own words: what it counts, the number, its label."""
    label = f"pilot, {rec['model']}: not a result of the study" if rec["label"] == "pilot" else rec["label"]
    hand = ", read by hand" if rec.get("read_by_hand") else ""
    out = {k: rec.get(k) for k in ("id", "what", "text", "label", "model", "link", "read_by_hand")}
    return {"answer": f"From the pages: {rec['what']}: {rec['text']} ({label}{hand}).", "refused": False, "reason": "from_pages",
            "numbers": [out], "links": links[-1:] or [link_of(rec)], "quotes": quotes(named), "tool_calls": calls}


def shown(link, named, calls):
    """An answer to "show me": the page moves to the link, and the words are what show() said it shows."""
    said = next((" ".join(r.get("shows") or []) for n, r in reversed(named) if n == "show" and r.get("link") == link["link"]), None)
    return {"answer": f"Opened {link['title']}" + (f": {said}." if said else "."), "refused": False, "reason": "shown",
            "numbers": [], "links": [link], "quotes": quotes(named), "tool_calls": calls}


# ---- the server -------------------------------------------------------------------------------------------------
def local(origin):
    return bool(origin) and re.match(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$", origin) is not None


def create_app(complete, origins=(), meaning=None, daily_cap=None):
    """The Flask app of the chatbot. Browsers may call it from localhost and from the origins given. Behind one proxy
    (Azure Container Apps' ingress) the client's address is read from X-Forwarded-For, so the limit per address counts
    readers and not the proxy. daily_cap: after that many questions in a UTC day, every question is answered
    "unavailable" (a guard on the cost of an API model); None: no cap."""
    from flask import Flask, jsonify, request
    from werkzeug.middleware.proxy_fix import ProxyFix

    app = Flask(__name__)
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1)
    recent = defaultdict(deque)
    today = {"day": None, "n": 0}
    lock = threading.Lock()  # the counters are this process's: one process, threads (deploy/guide/Dockerfile)

    @app.after_request
    def cors(resp):
        origin = request.headers.get("Origin")
        if local(origin) or origin in origins:
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
            resp.headers["Vary"] = "Origin"
        return resp

    @app.get("/health")
    def health():
        return jsonify({"ok": True, "model": getattr(complete, "name", None), "meaning": meaning is not None,
                        "max_question": guard.MAX_QUESTION})

    @app.route("/ask", methods=["POST", "OPTIONS"])
    def answer():
        if request.method == "OPTIONS":
            return "", 204
        now = time.time()
        with lock:
            times = recent[request.remote_addr]
            while times and now - times[0] > 60:
                times.popleft()
            if len(times) >= PER_MINUTE:
                return jsonify({"answer": "Too many questions at once. Try again in a minute.", "refused": True, "reason": "rate", "numbers": [], "links": [],
                                "quotes": [], "suggestions": [], "go": False, "compare": None}), 429
            times.append(now)
            day = time.strftime("%Y-%m-%d", time.gmtime(now))
            if today["day"] != day:
                today.update(day=day, n=0)
            today["n"] += 1
            capped = daily_cap is not None and today["n"] > daily_cap
        if capped:
            return jsonify(refusal("unavailable")), 503
        body = request.get_json(silent=True) or {}
        history = body.get("history") if isinstance(body.get("history"), list) else []
        try:
            return jsonify(ask(str(body.get("question", "")), complete, body.get("scene"), body.get("view"), history, meaning))
        except (urllib.error.URLError, OSError, KeyError, ValueError):
            return jsonify(refusal("unavailable")), 503

    return app


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--server", default="http://127.0.0.1:8080", help="llama-server with the chat model")
    ap.add_argument("--mock", action="store_true", help="no model: a scripted guide")
    ap.add_argument("--port", type=int, default=5056)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--origin", action="append", default=[], help="a site origin that may call this server, besides localhost")
    ap.add_argument("--ask", help="answer one question on the command line and exit")
    ap.add_argument("--embed", default="http://127.0.0.1:8081",
                    help="llama-server with the embedding model (meaning.py); 'none': requests are read by keywords")
    args = ap.parse_args(argv)
    model = MockModel() if args.mock else ServerModel(args.server)
    if not args.mock and model.name is None:
        print(f"no llama-server at {args.server}: start it (tools/llama_server.ps1) or use --mock", file=sys.stderr)
        return 2
    sense = None
    if args.embed != "none":
        embed = meaning.ServerEmbedder(args.embed)
        if embed.ready():
            sense = meaning.Meaning(embed)
        else:
            print(f"no embedding model at {args.embed}: requests are read by keywords (meaning.py says how to start it)", file=sys.stderr)
    if args.ask:
        print(json.dumps(ask(args.ask, model, meaning=sense), ensure_ascii=False, indent=1))
        return 0
    print(f"chatbot on http://{args.host}:{args.port}  model: {model.name}  requests read by: {'meaning' if sense else 'keywords'}")
    create_app(model, args.origin, sense).run(host=args.host, port=args.port, threaded=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
