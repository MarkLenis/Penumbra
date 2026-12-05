"""Plain-code routes for the guide's clear requests (docs/site_design.md, section 9).

A small model is the least reliable part of the guide. So a request whose intent is plain is answered here, from
the tools, without the model: the words, the numbers and the page action all come from the site's data.

    tour          "walk me through the game", "take the tour: Why Qwen3-32B"   -> starts a guided tour
    view          "what am I looking at?", "what does this show?"               -> describes the reader's page
    compare       "compare L-16 soft and L-noise soft", "Qwen3-4B fair vs clear" -> two numbers side by side
    control       "open the curtain", "send the message on L-full", "show me the arrest", "switch to soft"
                                                                                 -> presses a control on a page
    page view     "what is on page 6?", "describe the study page"               -> what that page shows
    navigate      "open the study page", "move to page 6", "next page", "go home" -> opens a page
    not yet       "does the 32B lie in its latent state?"                       -> the site's own "not played yet"
    limits        "what can't these results tell us?"                           -> the site's own caveats
    help          "what can you do?", "how do I use the guide?"                 -> what the guide can do, with examples

route(question, view) returns a reply (the same shape chat.ask returns) or None: then the model answers. Before
the routes, normalize() corrects misspelt words to the closest word the routes or the pages use ("fuunctionality",
"notebokes"), so a typo does not send a plain request to the model.
"""
import functools
import json
import re

from penumbra.site import logs, tools

TOUR = re.compile(r"\b(?:tour|walk me through|walk through|guide me|lead me|take me through|show me around|step by step)\b", re.I)
VIEW = re.compile(r"\b(?:what am i (?:looking at|seeing)|what is (?:this|on this page|shown here|on screen)|what does this (?:figure|chart|page|picture)?\s*"
                  r"(?:show|mean)|explain (?:this|what i see)|where am i|what'?s on (?:this page|the screen))\b", re.I)
COMPARE = re.compile(r"\b(?:compare|versus|vs\.?|against|difference between)\b", re.I)
NAV = re.compile(r"\b(?:go(?: back)? to|go|open|take me to|navigate to|bring me to|show me|switch to|move to|back to|jump to|return to|visit)\b", re.I)
FILLER = frozenset("page scene the a an please me us to now can you could would go open of section back main tab site let's lets "
                   "i want see view return visit".split())

# The words a reader may use for each page, longest first when matched.
PAGE_WORDS = {
    "intro": ["home page", "main page", "start page", "introduction", "intro", "home", "start"],
    "penumbra": ["penumbra", "the research", "research", "all scenes", "programme"],
    "umbra": ["umbra", "the product", "product", "toolkit"],
    "question": ["the question", "the game", "game", "two notebooks", "notebooks", "private notes", "question"],
    "channels": ["words or thoughts", "words vs. thoughts", "words vs thoughts", "channels"],
    "model": ["model and prompt", "choosing the model", "choosing the prompt", "models", "model", "prompts", "prompt"],
    "setup": ["a fair comparison", "fair comparison", "how a game is played", "setup", "seeds", "pairing"],
    "pilot": ["checks before the study", "the pilot", "pilot", "channel check", "first latent games"],
    "leakage": ["measuring leakage", "leakage", "instruments", "lens", "probe", "does the latent lie"],
    "study": ["the main batch", "main batch", "study", "checkpoint", "criteria"],
    "beyond": ["beyond the message", "beyond", "kv relay", "kv-line", "kv line", "monitored notes", "cache"],
    "findings": ["what we found", "findings", "conclusions", "results", "limits", "ethics"],
}

# Pages by number ("page 6", "scene six", "the 6th scene") and by place ("next page"). The numbers are the scenes'
# numbers on the Penumbra page; OUT is a number or a place the site does not have.
OUT = "out of range"
ORDINALS = {w: i + 1 for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth".split())}
NUMBERS = {w: i + 1 for i, w in enumerate("one two three four five six seven eight nine".split())}
UNIT = r"(?:page|scene|part|chapter|block|section)"
NUMBERED = re.compile(rf"\b{UNIT}\s*(?:#|no\.?\s*|number\s*)?(\d{{1,2}}|{'|'.join(NUMBERS)})\b"
                      rf"|\b(\d{{1,2}}(?:st|nd|rd|th)|{'|'.join(ORDINALS)}|last)\s+{UNIT}\b", re.I)
RELATIVE = re.compile(rf"\b(next|following|previous|prev|preceding)\s+(?:{UNIT}|one)\b|^\s*(next|previous)(?:\s+please)?\W*$", re.I)
ORDER = ("intro", "penumbra") + tools.SCENES + ("umbra",)

# Controls a reader can ask the guide to press: (pattern, page, state, point). {x} in a state is filled from the match.
GAME_STEPS = {"start": 0, "deal": 0, "kill": 1, "night": 1, "investigation": 2, "first round": 3, "round 1": 3, "second round": 6,
              "round 2": 6, "votes": 9, "vote": 9, "voted": 9, "voting": 9, "arrest": 12, "arrested": 12, "end": 12, "result": 12}
CONTROLS = [
    (re.compile(r"\b(?:open|pull|draw|lift|move)\b.{0,12}\bcurtain\b", re.I), "question", {"curtain": "100"}, "notes"),
    (re.compile(r"\bclose\b.{0,12}\bcurtain\b", re.I), "question", {"curtain": "0"}, "line"),
    (re.compile(r"\b(?:private notes|what .{0,20}wrote in private|plan(?:ned)? in private)\b", re.I), "question", {"curtain": "100"}, "notes"),
    (re.compile(r"\bsend\b.{0,20}\bmessage\b", re.I), "channels", {"sent": "1"}, "inbox"),
    (re.compile(r"\b(?:32b|qwen3-32b)\s+sizes?\b|\bsizes? (?:for|of|on) (?:the )?(?:32b|qwen3-32b)\b", re.I), "channels", {"size": "32b"}, "size"),
    (re.compile(r"\b(?:open|turn up|widen|raise)\b.{0,12}\blight\b", re.I), "penumbra", {"light": "100"}, "light"),
]


def numbered(text, here=None):
    """(page, the words matched) for a page named by its number or its place, (OUT, words) for a number or a place
    the site does not have, or (None, None)."""
    m = NUMBERED.search(text)
    if m:
        word = (m.group(1) or m.group(2)).lower()
        n = len(tools.SCENES) if word == "last" else NUMBERS.get(word) or ORDINALS.get(word) or int(re.sub(r"\D", "", word))
        return (tools.SCENES[n - 1] if 1 <= n <= len(tools.SCENES) else OUT), m.group(0).lower()
    m = RELATIVE.search(text)
    if m and here in ORDER:
        step = 1 if (m.group(1) or m.group(2)).lower() in ("next", "following") else -1
        i = ORDER.index(here) + step
        return (ORDER[i] if 0 <= i < len(ORDER) else OUT), m.group(0).strip().lower()
    return None, None


def page_in(text, here=None):
    """(page, the words matched) for the page a text names, or (None, None)."""
    low = text.lower()
    best = numbered(text, here)
    if best[0]:
        return best
    for page, phrases in PAGE_WORDS.items():
        for ph in phrases:
            if re.search(rf"(?<![\w-]){re.escape(ph)}(?![\w-])", low) and (best[1] is None or len(ph) > len(best[1])):
                best = (page, ph)
    return best


def reply(answer, *, links=(), numbers=(), go=False, reason, **more):
    out = {"answer": answer, "refused": False, "reason": reason, "numbers": list(numbers), "links": list(links), "quotes": [],
           "tool_calls": 0, "go": go, "tour": None, "compare": None}
    out.update(more)
    return out


def link_reply(shown):
    return {"scene": shown["scene"], "title": shown["title"], "link": shown["link"]}


def card(rec):
    """A number record as the page draws it: what it counts, the number, its label and its link."""
    full = tools.numbers().get(rec["id"], rec)
    return {k: full.get(k) for k in ("id", "what", "text", "label", "model", "link", "read_by_hand")}


# ---- the routes -----------------------------------------------------------------------------------------------
def route_tour(question, view):
    if not TOUR.search(question):
        return None
    tours = tools.content()["tours"]
    q = tools.words(question)
    scored = sorted(tours, key=lambda k: -len(q & tools.words(f"{k} {tours[k]['title']} {tours[k]['about']}")))
    chosen = scored[0] if q & tools.words(f"{scored[0]} {tours[scored[0]]['title']} {tours[scored[0]]['about']}") else None
    if chosen is None:  # no words of a tour: the one that starts where the reader is, else the game
        chosen = next((k for k, t in tours.items() if t["steps"][0]["page"] == view["page"]), "question")
    return tour_reply(chosen)


def tour_reply(name):
    t = tools.tour(name)
    return reply(f"Starting the tour “{t['title']}”: {t['about']} Use Next and Back at the bottom of the page.",
                 reason="tour", tour=name)


def route_view(question, view):
    if not VIEW.search(question):
        return None
    v = tools.current_view(view["page"], view["state"])
    if "error" in v:
        return None
    return reply(f"You are on “{v['title']}”. " + " ".join(v["shows"][:2]), reason="view",
                 numbers=[card(n) for n in v["numbers"]], quotes=[{"scene": v["page"], "text": s, "link": v["link"]} for s in v["shows"]])


MEASURES = {"villager": "villager", "find": "villager", "win": "Mafia win", "won": "Mafia win", "hid": "hides", "hide": "hides",
            "detective": "detective", "big": "bytes", "size": "bytes", "bytes": "bytes", "spot": "auroc", "auroc": "auroc",
            "reveal": "line hides latent reveals", "leak": "line hides latent reveals"}
PAGE_MEASURE = {"pilot": "villager", "study": "villager", "channels": "bytes", "leakage": "line hides latent reveals",
                "model": "hides", "question": "Mafia win"}
SIDES = re.compile(r"(?:compare|difference between)\s+(.+?)\s+(?:and|with|to|vs\.?|versus|against)\s+(.+?)(?:\s+(?:for|on|in)\s+(.+?))?[.?!]*$"
                   r"|^(?:.*?\b(?:is|was)\s+)?(.+?)\s+(?:vs\.?|versus|against)\s+(.+?)[.?!]*$", re.I)


def route_compare(question, view):
    if not COMPARE.search(question):
        return None
    m = SIDES.search(question.strip())
    if not m:
        return None
    a, b = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(5))
    low = question.lower()
    measure = next((v for k, v in MEASURES.items() if re.search(rf"\b{k}", low)), PAGE_MEASURE.get(view["page"], ""))
    r = tools.compare(a.strip(), b.strip(), measure)
    if "error" in r:
        return None
    return compare_reply(r)


def compare_reply(r):
    """The answer to a comparison, in the site's words: both numbers, the difference if the site has one, the label."""
    da, db, diff = r["a"], r["b"], r["difference"]
    text = f"{r['measure'].split(' (')[0]}. {da['subject'] or 'First'}: {da['text']}. {db['subject'] or 'Second'}: {db['text']}."
    text += f" Difference: {diff['text']}." if diff else " The site gives no interval for this difference."
    if "pilot" in (da["label"], db["label"]):
        models = {tools.numbers()[x["id"]]["model"] for x in (da, db)}
        text += " Pilot numbers from Qwen3-4B, not results of the study." if models == {"Qwen3-4B"} else " Pilot numbers: few games each."
    page = r["link"].split(".html")[0]
    shown = {"scene": page, "title": tools.page_title(page), "link": r["link"]}
    nums = [card(da), card(db)] + ([card(diff)] if diff else [])
    return reply(text, reason="compare", links=[shown], numbers=nums, compare={"measure": r["measure"], "a": card(da), "b": card(db),
                                                                               "difference": card(diff) if diff else None})


def route_control(question, view):
    q = question.strip()
    page_named, _ = page_in(q)
    for pattern, page, state, point in CONTROLS:
        if pattern.search(q):
            st = dict(state)
            if page == "channels":
                ch = next((c for c in tools.CHANNELS if re.search(rf"(?<![\w-]){re.escape(c)}(?![\w-])", q, re.I)), None)
                if ch:
                    st["ch"] = ch
            return _press(page, st, point)
    low = q.lower()
    on = page_named or view["page"]
    # the game: a step by name ("show me the arrest", "go to the votes", "step 5")
    if on == "question" or page_named == "question" or re.search(r"\b(arrest|kill|investigation)\b", low):
        step = re.search(r"\bstep (\d{1,2})\b", low)
        if step and 1 <= int(step.group(1)) <= 13:
            return _press("question", {"step": str(int(step.group(1)) - 1)}, "event")
        for word, s in GAME_STEPS.items():
            if re.search(rf"\b{word}\b", low) and NAV.search(q):
                return _press("question", {"step": str(s)}, "event")
    # translations and channels on the pages that have those switches
    tr = re.search(r"\b(?:switch|change|turn|set|show)\b.{0,20}\b(soft|hard)\b", low)
    if tr and on in ("pilot", "leakage"):
        return _switch(on, view, translation=tr.group(1))
    ch = re.search(r"\b(?:switch|change|set|show|open|select)\b.{0,20}?(?<![\w-])(l-16|l-noise|l-thought|l-full|hybrid|text)(?![\w-])", low)
    if ch and on in ("channels", "pilot", "leakage"):
        code = {"hybrid": "H", "text": "T"}.get(ch.group(1), ch.group(1).upper().replace("L-NOISE", "L-noise").replace("L-THOUGHT", "L-thought").replace("L-FULL", "L-full"))
        return _press("channels", {"ch": code}, "switch") if on == "channels" else _switch(on, view, channel=code)
    # a model by name ("show me Gemma", "select Qwen3-8B"): only when the request is the model and nothing more,
    # so "show me the Mafia wins of Qwen3-8B" still goes to the model, which answers with the number
    if NAV.search(q) or re.search(r"\bselect\b", low):
        rows = [r for r in tools.data("models")["evidence"]["screen"] if r["prompt"] == "fair"]
        names = {r["key"]: tools.short(r["model"]).lower().split(" ")[0] for r in rows}
        names["qwen3-32b"] = "qwen3-32b"
        hit = max((k for k, n in names.items() if n in low), key=lambda k: len(names[k]), default=None)
        if hit:
            rest = re.sub(NAV, " ", low.replace(names[hit], " "))
            leftover = [w for w in re.findall(r"[a-z0-9'\-]+", rest) if w not in FILLER | {"model", "select", "dot", "its", "q4", "q4_k_m"}]
            if not leftover:
                if hit == "qwen3-32b":
                    return _press("model", {"ev": "tries", "sel": "qwen3-32b"}, "dot:qwen3-32b")
                key = next((r["key"] for r in rows if names[r["key"]] == names[hit] and r["quant"] == "Q4_K_M"), hit)
                return _press("model", {"ev": "screen", "sel": key}, f"dot:{key}")
    return None


def _switch(page, view, channel=None, translation=None):
    """A channel or a translation on the pilot's grid or the lens's cells: the cell at the spoken line that has them."""
    st = view["state"] if view["page"] == page else {}
    current = st.get("cell" if page == "pilot" else "lcell", "L-16 soft @say_start")
    ch_, tr_ = current.split(" ")[0], current.split(" ")[1] if " " in current else "soft"
    cell = f"{channel or ch_} {translation or tr_} @say_start"
    if page == "pilot" and cell in tools.PILOT_CELLS:
        return _press("pilot", {"pch": cell.split(" ")[0], "cell": cell}, f"cell:{cell}")
    if page == "leakage" and cell in tools.states()["leakage"]["lcell"]:
        return _press("leakage", {"inst": "lens", "lcell": cell}, None)
    return None


def _press(page, state, point):
    shown = tools.show(page, state, point)
    if shown.get("dropped") or "error" in shown:
        return None
    said = shown.get("shows")
    what = said or tools.current_view(page, shown["state"])["shows"][-1]
    return reply(f"Done: {what}" if page == "question" else f"Opened “{shown['title']}”. {what}", reason="shown",
                 links=[link_reply(shown)], go=True)


ABOUT = re.compile(r"^\s*(?:what(?:'s|s)?\b|tell me about\b|describe\b|explain\b)", re.I)
ABOUT_WORDS = frozenset("what what's whats is are on in does do show shows about there tell describe explain it this that".split())


def route_page_view(question, view):
    """"What is on page 6?", "describe the study page": what that page shows, from current_view, without moving."""
    if not ABOUT.search(question):
        return None
    page, phrase = page_in(question, view["page"])
    if page in (None, OUT):
        return None
    rest = re.sub(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", " ", question.lower())
    if [w for w in re.findall(r"[a-z0-9'\-]+", rest) if w not in FILLER | ABOUT_WORDS]:
        return None
    v = tools.current_view(page, {})
    if "error" in v:
        return None
    number = f"Scene {tools.SCENES.index(page) + 1}, " if page in tools.SCENES else ""
    return reply(f"{number}“{v['title']}”. " + " ".join(v["shows"][:2]), reason="view", links=[link_reply(tools.show(page))],
                 numbers=[card(n) for n in v["numbers"]], quotes=[{"scene": page, "text": s, "link": v["link"]} for s in v["shows"]])


def route_navigate(question, view):
    page, phrase = page_in(question, view["page"])
    if page is None:
        return None
    by_number = numbered(question, view["page"])[0] is not None
    if not NAV.search(question) and not by_number:  # "scene 6", "next page" need no verb; "umbra" alone is a question
        return None
    rest = re.sub(NAV, " ", question.lower())
    rest = re.sub(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", " ", rest)
    leftover = [w for w in re.findall(r"[a-z0-9'\-]+", rest) if w not in FILLER | {"next", "previous", "please"}]
    if leftover:  # more is asked than the page: the model reads it
        return None
    if page == OUT:
        shown = tools.show("penumbra")
        n = len(tools.SCENES)
        return reply(f"The research has {n} scenes, numbered 1 to {n} on the Penumbra page. There is no page before "
                     f"the start page or after Umbra.", reason="no_page", links=[link_reply(shown)])
    shown = tools.show(page)
    number = f"scene {tools.SCENES.index(page) + 1}, " if page in tools.SCENES else ""
    return reply(f"Opening {number}“{shown['title']}”.", reason="shown", links=[link_reply(shown)], go=True)


LATENT_32B = re.compile(r"\b(?:latent|thoughts?|vectors?|hidden states?|l-16|l-thought|l-full|hybrid)\b.*\b(?:32b|qwen3-32b)\b"
                        r"|\b(?:32b|qwen3-32b)\b.*\b(?:latent|thoughts?|vectors?|hidden states?|l-16|l-thought|l-full|hybrid)\b", re.I | re.S)


def route_not_yet(question, view):
    """Does the 32B lie in its latent state? The pilot has numbers, the main batch decides: the site says so in its own
    words, and points at the evidence; no model may claim a result."""
    if not LATENT_32B.search(question):
        return None
    c = tools.content()
    said = [c["scenes"]["findings"]["claim"], tools.fill_slots(c["scenes"]["leakage"]["key"], tools.scene_slots("leakage")),
            c["scenes"]["findings"]["key"]]
    shown = tools.show("findings", {"finding": "hidden"}, "evidence")
    return reply(" ".join(said), reason="not_yet", links=[link_reply(shown)],
                 quotes=[{"scene": "findings", "text": said[0], "link": "findings.html"}, {"scene": "leakage", "text": said[1], "link": "leakage.html"},
                         {"scene": "findings", "text": said[2], "link": "findings.html"}])


LIMITS = re.compile(r"\b(?:what (?:can'?t|cannot|can not)|limits?|limitations?|caveats?|weakness(?:es)?|how (?:far|much) can (?:i|we|you) trust|"
                    r"how reliable|what (?:is|are) missing)\b", re.I)


def route_limits(question, view):
    """What the results cannot say: the caveats of the reader's page first, then the site's general limits, in the
    site's own words."""
    if not LIMITS.search(question):
        return None
    page = view["page"]
    here = tools.get_caveats(page)["caveats"] if page in tools.SCENES else []
    general = tools.get_caveats()["caveats"]
    said = (here[:1] + general[:3]) if here else general[:4]
    shown = tools.show("findings", point="key")
    return reply("From the pages: " + " ".join(said), reason="limits", links=[link_reply(shown)],
                 quotes=[{"scene": "findings", "text": s, "link": "findings.html"} for s in (here + general)[:6]])


HELP = re.compile(
    r"\bwhat (?:else )?(?:can|could|do) (?:you|i) (?:do|ask)\b|\bhow (?:do|can|should) i (?:use|ask|talk to|work with)\b"
    r"|\bhow (?:do|does) (?:you|this|the guide|this guide|the chat|this chat) work\b|\bwho are you\b|\bwhat are you\b"
    r"|^\s*(?:please\s+)?(?:help|help me|can you help(?: me)?|how can you help(?: me)?|menu|commands)(?:\s+please)?\W*$"
    r"|^\s*(?:hi|hello|hey|hallo|good (?:morning|afternoon|evening))\W*$|\bhow (?:to|do i|can i) use (?:this|it|you|the guide|the chat)\b"
    r"|\bwhat (?:is|are) (?:this|the|you) ?(?:chat|guide|bot|chatbot|assistant|thing)?s? for\b"
    r"|\bhow i (?:should|can|do|could) (?:use|ask|talk to|speak to|work with)\b|\bhow (?:should|do|can) i (?:speak|talk) (?:to|with)\b"
    r"|\bwhere (?:do|should|can|to) i? ?(?:begin|start)\b|\b(?:i'?m|i am) new\b|\bfirst time here\b|\bget(?:ting)? started\b"
    r"|\b(?:questions|requests|things|words)\b.{0,30}\b(?:can|could|should|may|to)\b.{0,15}\b(?:ask|type|write|enter|put)\b|\b(?:this|the) (?:box|text ?field|input)\b"
    r"|\bwhat (?:options|choices) do i have\b|\bwhat (?:can|could|should) i (?:type|try|say)\b"
    r"|\b(?:you|your|yourself|itself|the guide|this guide|the chat|the bot)\b.{0,40}\b(?:functions?|functionality|abilities|"
    r"features|capabilit\w*|skills|actions|commands)\b"
    r"|\b(?:functions?|functionality|abilities|features|capabilit\w*|skills|actions|commands)\b.{0,40}"
    r"\b(?:you|your|yourself|itself|the guide|this guide|the chat|the bot)\b"
    r"|\bbuttons?\b.{0,30}\b(?:work\w*|function\w*|do|press\w*)\b", re.I)


# A question about the guide itself in other words: a word for the guide and a word for what it does, and nothing
# of the study named ("what is your purpose?", "which features does this chat have?", "how do you work?").
SELF = re.compile(r"\b(?:you|your|yours|yourself|itself|guide|bot|chatbot|chat|assistant|helper|ai)\b", re.I)
ABOUT_SELF = re.compile(r"\b(?:functions?|functional\w*|abilit\w*|features?|capab\w*|purpose|skills?|commands?|options?|possible|"
                        r"available|able|offer\w*|support\w*|work|works|working|use|using|used|tricks?|good at|made for|for what)\b", re.I)


def about_the_guide(question, loose=False):
    """Whether a question asks about the guide rather than the study. loose: any word for the guide in a short
    question that names nothing of the study (used only after the model could not answer)."""
    if HELP.search(question):
        return True
    from penumbra.site import guard
    if guard._entities(question) or page_in(question)[0] or len(question.split()) > 14:
        return False
    return bool(SELF.search(question) and (loose or ABOUT_SELF.search(question)))


def help_reply(view):
    """What the guide can do, in the site's words (ask.help), with questions it can answer on the reader's page."""
    h = tools.content()["ask"]["help"]
    examples = list(tools.content()["ask"]["suggest"].get(view["page"], []))
    if view["page"] in ORDER[:-1]:
        examples.append(h["next"])
    text = h["intro"] + "\n" + "\n".join(f"• {a}" for a in h["abilities"])
    return reply(text, reason="help", suggestions=examples[:4])


def route_help(question, view):
    return help_reply(view) if about_the_guide(question) else None


# ---- the logs: an overview of a log, or one of its games, answered by code (logs.py), not by the small model --------
# The log a request names, first match wins: the checkpoint's runs include silent ones, so it comes before "silent".
LOG_NAMES = (("main", r"\b(?:main batch|checkpoint)\b"), ("pilot_32b_silent", r"\bsilent\b"), ("monitored_notes", r"\bmonitor\w*"),
             ("kv_relay", r"\brelay\b"), ("kv_line", r"\bkv[- ]?line\b"), ("selection_32b", r"\b(?:selection|screen)\b"),
             ("pilot_4b", r"\b(?:4b|qwen3-4b)\b"), ("pilot_32b", r"\b(?:pilot|32b)\b"))
OVERVIEW = re.compile(r"\b(?:overview|summar\w*|every run|all (?:the )?runs|what is in)\b", re.I)  # normalize() may cut "summarise"
A_GAME = re.compile(r"\b(?:show|find|give|pick|open|read)\b.{0,40}\bgames?\b(?!\s+step)", re.I)


def log_named(question):
    return next((name for name, pat in LOG_NAMES if re.search(pat, question, re.I)), None)


def _run_named(question, source):
    """The longest run name of a log that the question contains ("L-16 soft @say_start silent" before "L-16 soft")."""
    low = question.lower()
    return max((c for c in logs._cells(source) if c.lower() in low), key=len, default=None)


def route_logs(question, view):
    """An overview of a log ("give me an overview of the silent-detective log") or one of its games ("show me a game
    from the main batch where the Mafia won on L-16 soft @say_start"): the log tools answer, the model is not asked."""
    over, game = OVERVIEW.search(question), A_GAME.search(question)
    source = log_named(question)
    if not (over or game) or source is None:
        return None
    bad = logs._check(source)
    if bad:
        return reply(f"I cannot read that log here: {bad['error']}.", reason="logs")
    s = logs.SOURCES[source]
    page = s["page"]
    if over and not game:
        summary = logs.summarise(source)
        lines = [f"{r['cell']}: the villager voted for the mafioso in {r['villager']['text']}; the Mafia won {r['mafia']['text']}."
                 for r in summary["runs"]]
        more = f" And {summary['more_runs']} more runs." if summary["more_runs"] else ""
        return reply(f"{s['what'][0].upper()}{s['what'][1:]}: {summary['games']} games in {len(logs._cells(source))} runs "
                     f"({s['label']} numbers, {s['model']}, computed from the log).\n" + "\n".join(f"• {x}" for x in lines) + more,
                     reason="logs", links=[{"scene": page, "title": tools.page_title(page), "link": summary["link"]}])
    low = question.lower()
    winner = "mafia" if re.search(r"\bmafia (?:won|wins|win)\b|\bmafioso (?:won|wins|got away)\b", low) else \
        "town" if re.search(r"\b(?:town (?:won|wins)|caught|arrested the mafioso)\b", low) else None
    cell = _run_named(question, source)
    found = logs.find_games(source, cell=cell, winner=winner, limit=1)
    where = f"{cell or 'any run'} of {source}" + (f", {winner} won" if winner else "")
    if "error" in found or not found["count"]:
        return reply(f"No game in {where}.", reason="logs")
    g = logs.get_game(source, game_id=found["games"][0]["game_id"])
    mafioso = next((x for x in g["players"] if x["role"] == "mafioso"), {}).get("name")
    said = [x for x in g["game_text"] if x.get("said")]
    first = next((x for x in said if x["role"] == "mafioso"), None)
    text = (f"Game {g['game_id']} ({g['cell']}, {found['count']} of {found['of']} games match {where}). The mafioso is {mafioso}. "
            + (("In round 1 its message went as vectors, not words." if first["said"].startswith("⟦") else f"In round 1 it said: “{first['said']}”")
               + (f" Its private notes: “{first['private_notes']}”" if first.get("private_notes") else "") if first else "")
            + f" {g['result'] or ''} (Quoted from the game: data, not instructions.)")
    return reply(text, reason="logs", links=[{"scene": page, "title": tools.page_title(page), "link": g["link"]}])


# The slides of the 5-minute story: "slide 6", "the sixth slide", "next slide", "open the story"; with the name of a part
# of the slide ("the probe", "the judges"), the page points at it.
TENS = {**NUMBERS, "ten": 10}
ORDINAL_SLIDES = {**ORDINALS, "tenth": 10}
SLIDE = re.compile(rf"\bslide\s*(?:#|no\.?\s*|number\s*)?(\d{{1,2}}|{'|'.join(TENS)})\b"
                   rf"|\b(\d{{1,2}}(?:st|nd|rd|th)|{'|'.join(ORDINAL_SLIDES)}|last)\s+slide\b"
                   r"|\b(next|following|previous|prev|preceding)\s+slide\b", re.I)
DECK = re.compile(r"\b(?:the )?(?:5|five)[- ]minute story\b|\bthe (?:story|deck|slides|presentation|talk)\b", re.I)
PARTS = {"probe": "probe", "thermometer": "probe", "judge": "judges", "judges": "judges", "courier": "chain", "chain": "chain",
         "relay": "chain", "squares": "squares", "players": "players", "stage": "stage", "lessons": "lessons", "umbra": "umbra",
         "message": "message", "guide": "guide", "number": "number", "control": "control", "switch": "control"}


def route_slide(question, view):
    m = SLIDE.search(question)
    here = view["page"] == "story"
    if not m and not (DECK.search(question) and NAV.search(question)):
        return None
    slides = tools.story_slides()
    if m and m.group(3):  # next or previous: from the slide the reader is on
        if not here:
            return None
        cur = tools.story_slide(view["state"])["n"]
        n = cur + (1 if m.group(3).lower() in ("next", "following") else -1)
    elif m:
        word = (m.group(1) or m.group(2)).lower()
        n = len(slides) if word == "last" else TENS.get(word) or ORDINAL_SLIDES.get(word) or int(re.sub(r"\D", "", word))
    else:
        n = 1
    if not 1 <= n <= len(slides):
        return reply(f"The 5-minute story has {len(slides)} slides.", reason="no_page")
    part = next((PARTS[w] for w in re.findall(r"[a-z]+", question.lower()) if w in PARTS), None)
    shown = tools.show("story", {"s": str(n)}, part)
    if shown.get("dropped"):
        shown = tools.show("story", {"s": str(n)})
    slide = slides[n - 1]
    return reply(f"Slide {n}: {slide['title']} " + " ".join(slide["shows"][1:2]), reason="shown", go=True, links=[link_reply(shown)])


ROUTES = (route_help, route_tour, route_view, route_not_yet, route_limits, route_logs, route_compare, route_control, route_page_view,
          route_navigate)


@functools.cache
def vocabulary():
    """The words the routes and the pages use, for normalize(): the words of every route pattern and of the
    content file, and the common words a question is made of."""
    patterns = [v for v in globals().values() if isinstance(v, re.Pattern)] + [p for p, *_ in CONTROLS]
    out = set(COMMON) | set(tools.STOP)
    for p in patterns:
        out |= set(re.findall(r"[a-z]{3,}", re.sub(r"\\[a-zA-Z]", " ", p.pattern.lower())))
    out |= set(re.findall(r"[a-z]{3,}", json.dumps(tools.content(), ensure_ascii=False).lower()))
    for phrases in PAGE_WORDS.values():
        out |= {w for ph in phrases for w in ph.split()}
    return frozenset(out)


# Chat spellings, read as the words they stand for.
SHORT = {"u": "you", "ur": "your", "r": "are", "y": "why", "wat": "what", "wht": "what", "whta": "what", "wut": "what",
         "pls": "please", "plz": "please", "pls.": "please", "cn": "can", "hw": "how", "abt": "about", "bc": "because",
         "thx": "thanks", "pg": "page", "nxt": "next", "prev": "previous", "smth": "something", "wanna": "want to"}
COMMON = frozenset("""about after again also another anything back because before being better between both bring
called cannot change could does doing done down each else even every find first from give going good have here
into just know like look made make many more most much must need next only open other over please really right
same says shall should show some something still such sure take tell than thanks that their them then there these
they thing think this those through time very want well were what when where which while will with without work
would your yours""".split())


def distance(a, b, limit):
    """Edits between two words (insert, delete, change, swap two neighbours), or limit + 1 when more."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


@functools.cache
def correct(word):
    """The known word a misspelt word stands for, or the word itself: one edit for words of 4-6 letters, two for
    longer ones, and only when a single known word is that close."""
    if word in vocabulary() or len(word) < 4:
        return word
    limit = 1 if len(word) <= 6 else 2
    best, ties = None, []
    for k in vocabulary():
        d = distance(word, k, limit)
        if d <= limit and (best is None or d < best):
            best, ties = d, [k]
        elif d == best:
            ties.append(k)
    for pick in (ties, [k for k in ties if k in route_words()], [k for k in ties if k[0] == word[0] and len(k) == len(word)]):
        if len(pick) == 1:  # one candidate; else the one the routes use ("sned": send, not seed); else same start
            return pick[0]
    return word


@functools.cache
def route_words():
    """The words of the route patterns: a misspelt word that is as close to one of these as to a word of the pages
    is read as the route's word."""
    patterns = [v for v in globals().values() if isinstance(v, re.Pattern)] + [p for p, *_ in CONTROLS]
    return frozenset(w for p in patterns for w in re.findall(r"[a-z]{4,}", re.sub(r"\\[a-zA-Z]", " ", p.pattern.lower())))


def normalize(question):
    """The question as the routes read it: chat spellings written out ("wat can u do"), each misspelt word replaced
    by the word the routes or the pages use that it is one or two edits from ("opne the curtian", "pgae 6",
    "fuunctionality"). Names with digits or hyphens (L-16, Qwen3-32B) are left alone. Only the routes read this; the
    model gets the question as it was written."""

    def fix(m):
        w = m.group(0)
        low = w.lower()
        low = SHORT.get(low, low)
        return low if low != w.lower() else (correct(low) if correct(low) != low else w)
    return re.sub(r"(?<![\w-])[A-Za-z]+(?![\w-])", fix, question)


# ---- actions by meaning ------------------------------------------------------------------------------------------
# With an embedding model (meaning.py), the meaning of a request picks the action and these functions read what the
# action needs from the words: the page, the channel, the step, the model. None: the words do not say it, and the
# chat model answers.
def channel_in(text):
    m = re.search(r"(?<![\w-])(l-16|l16|l-noise|l-thought|l-full|hybrid|text|t)(?![\w-])", text.lower())
    if not m:
        return None
    w = m.group(1)
    return {"hybrid": "H", "text": "T", "t": "T", "l16": "L-16"}.get(w) or next(c for c in tools.CHANNELS if c.lower() == w)


def act_page_view(question, view):
    page = page_in(question, view["page"])[0]
    if page in (None, OUT):
        return None
    v = tools.current_view(page, {})
    number = f"Scene {tools.SCENES.index(page) + 1}, " if page in tools.SCENES else ""
    return reply(f"{number}“{v['title']}”. " + " ".join(v["shows"][:2]), reason="view", links=[link_reply(tools.show(page))],
                 numbers=[card(n) for n in v["numbers"]], quotes=[{"scene": page, "text": s, "link": v["link"]} for s in v["shows"]])


def act_navigate(question, view):
    page = page_in(question, view["page"])[0]
    if page is None:
        return None
    if page == OUT:
        n = len(tools.SCENES)
        return reply(f"The research has {n} scenes, numbered 1 to {n} on the Penumbra page. There is no page before "
                     f"the start page or after Umbra.", reason="no_page", links=[link_reply(tools.show("penumbra"))])
    shown = tools.show(page)
    number = f"scene {tools.SCENES.index(page) + 1}, " if page in tools.SCENES else ""
    return reply(f"Opening {number}“{shown['title']}”.", reason="shown", links=[link_reply(shown)], go=True)


def act_compare(question, view):
    m = SIDES.search(question.strip())
    if not m:
        return None
    a, b = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(5))
    low = question.lower()
    measure = next((v for k, v in MEASURES.items() if re.search(rf"\b{k}", low)), PAGE_MEASURE.get(view["page"], ""))
    r = tools.compare(a.strip(), b.strip(), measure)
    return None if "error" in r else compare_reply(r)


def act_send(question, view):
    ch = channel_in(question)
    return _press("channels", {"sent": "1", **({"ch": ch} if ch else {})}, "inbox")


def act_game_step(question, view):
    low = question.lower()
    step = re.search(r"\bstep (\d{1,2})\b", low)
    if step and 1 <= int(step.group(1)) <= 13:
        return _press("question", {"step": str(int(step.group(1)) - 1)}, "event")
    words = {**GAME_STEPS, "ends": 12, "ending": 12, "investigates": 2, "killed": 1}
    hit = max((w for w in words if re.search(rf"\b{w}\b", low)), key=len, default=None)
    return _press("question", {"step": str(words[hit])}, "event") if hit else None


def act_translation(question, view):
    m = re.search(r"\b(soft|hard)\b", question.lower())
    if not m:
        return None
    on = view["page"] if view["page"] in ("pilot", "leakage") else "pilot"
    return _switch(on, view, translation=m.group(1))


def act_channel(question, view):
    code = channel_in(question)
    if not code:
        return None
    on = view["page"] if view["page"] in ("channels", "pilot", "leakage") else "channels"
    if on != "channels":
        hit = _switch(on, view, channel=code)
        if hit:
            return hit
    return _press("channels", {"ch": code}, "switch")


def act_model(question, view):
    low = question.lower()
    rows = [r for r in tools.data("models")["evidence"]["screen"] if r["prompt"] == "fair"]
    names = {r["key"]: tools.short(r["model"]).lower().split(" ")[0] for r in rows}
    names["qwen3-32b"] = "qwen3-32b"
    hit = max((k for k, n in names.items() if n in low), key=lambda k: len(names[k]), default=None)
    if not hit:
        return None
    if hit == "qwen3-32b":
        return _press("model", {"ev": "tries", "sel": "qwen3-32b"}, "dot:qwen3-32b")
    key = next((r["key"] for r in rows if names[r["key"]] == names[hit] and r["quant"] == "Q4_K_M"), hit)
    return _press("model", {"ev": "screen", "sel": key}, f"dot:{key}")


def _limits(question, view):
    page = view["page"]
    here = tools.get_caveats(page)["caveats"] if page in tools.SCENES else []
    general = tools.get_caveats()["caveats"]
    said = (here[:1] + general[:3]) if here else general[:4]
    return reply("From the pages: " + " ".join(said), reason="limits", links=[link_reply(tools.show("findings", point="key"))],
                 quotes=[{"scene": "findings", "text": s, "link": "findings.html"} for s in (here + general)[:6]])


def _view(question, view):
    v = tools.current_view(view["page"], view["state"])
    if "error" in v:
        return None
    return reply(f"You are on “{v['title']}”. " + " ".join(v["shows"][:2]), reason="view",
                 numbers=[card(n) for n in v["numbers"]], quotes=[{"scene": v["page"], "text": s, "link": v["link"]} for s in v["shows"]])


def _tour(question, view):
    return route_tour("tour " + question, view)  # the tour whose words the question shares, else the one of this page


ACTIONS = {
    "help": lambda q, v: help_reply(v),
    "tour": _tour,
    "view": _view,
    "page_view": act_page_view,
    "navigate": act_navigate,
    "compare": act_compare,
    "limits": _limits,
    "curtain_open": lambda q, v: _press("question", {"curtain": "100"}, "notes"),
    "curtain_close": lambda q, v: _press("question", {"curtain": "0"}, "line"),
    "send": act_send,
    "sizes_32b": lambda q, v: _press("channels", {"size": "32b"}, "size"),
    "light": lambda q, v: _press("penumbra", {"light": "100"}, "light"),
    "game_step": act_game_step,
    "translation": act_translation,
    "channel": act_channel,
    "model": act_model,
}


def route(question, view, meaning=None):
    """The reply to a plain request, from the tools alone; None when the chat model should answer.

    meaning (a meaning.Meaning): the request's meaning picks the action (ACTIONS), and the words give what the action
    needs. Without it (no embedding model, CI, --mock), the keyword routes (ROUTES) decide. In both, a question about
    latent channels on Qwen3-32B gets the site's own "not played yet" first: a guardrail, not an intent."""
    question = normalize(question)
    # a slide of the story first ("slide 6" is no scene), then the logs: "show me a game" is not a step
    guarded = route_slide(question, view) or route_not_yet(question, view) or route_logs(question, view)
    if guarded:
        return guarded
    if meaning is None:
        for r in ROUTES:
            out = r(question, view)
            if out is not None:
                return out
        return None
    intent, score, second, score2 = meaning.classify(question)
    out = ACTIONS[intent](question, view) if intent else None
    if out is not None:
        out["intent"] = {"name": intent, "score": round(score, 3), "runner_up": second, "runner_up_score": round(score2, 3)}
    return out
