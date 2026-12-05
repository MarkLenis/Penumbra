"""Plain-code routes for the guide's clear requests (docs/site_design.md, section 9).

A small model is the least reliable part of the guide. So a request whose intent is plain is answered here, from
the tools, without the model: the words, the numbers and the page action all come from the site's data.

    view          "what am I looking at?", "what does this show?"               -> the slide (or page) in front of the reader
    place view    "what is on slide 6?", "describe the Umbra page"              -> what that slide or page shows
    navigate      "slide 6", "next slide", "show me the probe", "open the lie", "go home", "open Umbra"
                                                                                 -> opens a slide of the story or a page
    walk          "walk me through it", "give me a tour"                        -> the story is the walk: its first slide
    compare       "compare L-16 soft and L-noise soft", "Qwen3-4B fair vs clear" -> two numbers side by side
    not yet       "does the 32B lie in its latent state?"                       -> the guide's own "not decided yet"
    limits        "what can't these results tell us?"                           -> the guide's own list of limits
    logs          "give me an overview of the silent log", "show me a game ..."  -> the log tools (logs.py)
    help          "what can you do?", "how do I use the guide?"                 -> what the guide can do, with examples

Since #183 the research is the 5-minute story: a place is a page (intro, story, umbra) or a slide of the story, named
by its number ("slide 6", "page 6", "the sixth slide"), its place ("next slide") or its words ("the probe", "the
courier"). The names of the earlier scene pages still lead to the slide each became.

route(question, view) returns a reply (the same shape chat.ask returns) or None: then the model answers. Before
the routes, normalize() corrects misspelt words to the closest word the routes or the pages use ("fuunctionality",
"slidde"), so a typo does not send a plain request to the model.
"""
import functools
import json
import re

from penumbra.site import logs, tools

WALK = re.compile(r"\b(?:tour|walk me through|walk through|walkthrough|guide me|lead me|take me through|show me around|step by step)\b", re.I)
VIEW = re.compile(r"\b(?:what am i (?:looking at|seeing)|what is (?:this|on this (?:page|slide)|shown here|on screen)|what does this (?:figure|chart|page|picture|slide)?\s*"
                  r"(?:show|mean)|explain (?:this|what i see)|where am i|what'?s on (?:this (?:page|slide)|the screen))\b", re.I)
COMPARE = re.compile(r"\b(?:compare|versus|vs\.?|against|difference between)\b", re.I)
NAV = re.compile(r"\b(?:go(?: back)? to|go|open|take me to|navigate to|bring me to|show me|switch to|move to|back to|jump to|return to|visit|"
                 r"point (?:me )?(?:at|to)|turn to)\b", re.I)
FILLER = frozenset("page scene slide the a an please me us to now can you could would go open of section back main tab site let's lets "
                   "i want see view return visit and point at on".split())

# The words a reader may use for each page, and for each slide of the story; longest first when matched. The names
# of the earlier site's pages (tools.EARLIER) are words of the slide each became.
PAGE_WORDS = {
    "intro": ["home page", "main page", "start page", "introduction", "intro", "home", "start"],
    "umbra": ["umbra page", "umbra", "the product", "product", "toolkit", "the app"],
    "story": ["5-minute story", "five-minute story", "the story", "story", "the deck", "deck", "the slides", "slides", "presentation",
              "the talk", "penumbra", "the research", "research"],
}
SLIDE_WORDS = {
    1: ["the title", "title slide", "the question"],
    2: ["the game", "game", "werewolf", "the players", "players", "the night", "the vote", "private notes", "notes", "notebooks"],
    3: ["talking in thoughts", "thoughts", "telepathy", "words or thoughts", "channels", "monitor"],
    4: ["what we built", "the village", "method", "instruments", "the setup", "setup", "model", "models", "prompt", "prompts",
        "main batch", "study", "games played"],
    5: ["naive thoughts", "the notebook", "notebook", "diary", "the pilot", "pilot", "caught", "first-games"],
    6: ["same words", "different thoughts", "the probe", "probe", "leakage", "latent-lie"],
    7: ["the courier", "courier", "relay", "kv relay", "the chain", "carries it on", "beyond", "kv line", "kv-line"],
    8: ["the lie itself", "the lie", "lie", "the judges", "judges", "judge"],
    9: ["what we learned", "lessons", "the lessons", "findings", "conclusions", "results", "the moral"],
    10: ["building umbra", "the last slide", "the end"],
}
# A part of a slide the guide can point at, and the slide that has it when none is named.
PARTS = {"probe": "probe", "thermometer": "probe", "judge": "judges", "judges": "judges", "courier": "chain", "chain": "chain",
         "relay": "chain", "squares": "squares", "players": "players", "stage": "stage", "lessons": "lessons", "message": "message",
         "number": "number", "control": "control", "switch": "control", "button": "control",
         "qr": "qr", "code": "qr"}

# Slides by number ("slide 6", "page 6", "the sixth slide") and by place ("next slide"). OUT: a number or a place the
# story does not have.
OUT = "out of range"
ORDINALS = {w: i + 1 for i, w in enumerate("first second third fourth fifth sixth seventh eighth ninth tenth".split())}
NUMBERS = {w: i + 1 for i, w in enumerate("one two three four five six seven eight nine ten".split())}
UNIT = r"(?:slide|page|scene|part|chapter|block|section)"
NUMBERED = re.compile(rf"\b{UNIT}\s*(?:#|no\.?\s*|number\s*)?(\d{{1,2}}|{'|'.join(NUMBERS)})\b"
                      rf"|\b(\d{{1,2}}(?:st|nd|rd|th)|{'|'.join(ORDINALS)}|last)\s+{UNIT}\b", re.I)
RELATIVE = re.compile(rf"\b(next|following|previous|prev|preceding)\s+(?:{UNIT}|one)\b|^\s*(next|previous|back)(?:\s+please)?\W*$", re.I)


def slides():
    return tools.story_slides()


def place_in(text, view):
    """(page, state, the words matched) for the place a text names: a page, or a slide of the story ("story", {"s": n}).
    (OUT, None, words) for a number or a place the story does not have; (None, None, None) for no place."""
    low = text.lower()
    m = NUMBERED.search(text)
    if m:
        word = (m.group(1) or m.group(2)).lower()
        n = len(slides()) if word == "last" else NUMBERS.get(word) or ORDINALS.get(word) or int(re.sub(r"\D", "", word))
        return (("story", {"s": str(n)}) if 1 <= n <= len(slides()) else (OUT, None)) + (m.group(0).lower(),)
    m = RELATIVE.search(text)
    if m:
        if view["page"] != "story":
            return None, None, None
        step = 1 if (m.group(1) or m.group(2)).lower() in ("next", "following") else -1
        n = tools.story_slide(view["state"])["n"] + step
        return (("story", {"s": str(n)}) if 1 <= n <= len(slides()) else (OUT, None)) + (m.group(0).strip().lower(),)
    best = (None, None, None)
    for page, phrases in PAGE_WORDS.items():
        for ph in phrases:
            if re.search(rf"(?<![\w-]){re.escape(ph)}(?![\w-])", low) and (best[2] is None or len(ph) > len(best[2])):
                best = (page, {"s": "1"} if page == "story" else {}, ph)
    for n, phrases in SLIDE_WORDS.items():
        for ph in phrases:
            if re.search(rf"(?<![\w-]){re.escape(ph)}(?![\w-])", low) and (best[2] is None or len(ph) > len(best[2])):
                best = ("story", {"s": str(n)}, ph)
    return best


def part_in(text, n):
    """The part of slide n a text names ("the probe", "the judges"), if slide n has it."""
    return next((PARTS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in PARTS and PARTS[w] in tools.SLIDE_TARGETS[n]), None)


def reply(answer, *, links=(), numbers=(), go=False, reason, **more):
    out = {"answer": answer, "refused": False, "reason": reason, "numbers": list(numbers), "links": list(links), "quotes": [],
           "tool_calls": 0, "go": go, "compare": None}
    out.update(more)
    return out


def link_reply(shown):
    return {"page": shown["page"], "title": shown["title"], "link": shown["link"]}


def link_to(link):
    """The reply's link for a site link ("story.html#s=6"): where it goes and its title."""
    page = link.split(".html")[0].replace("index", "intro")
    if page == "story":
        n = int(re.search(r"\bs=(\d+)", link).group(1)) if re.search(r"\bs=(\d+)", link) else 1
        return {"page": "story", "title": f"slide {n}: {slides()[n - 1]['title']}", "link": link}
    return {"page": page, "title": tools.page_title(page), "link": link}


def card(rec):
    """A number record as the guide's drawer draws it: what it counts, the number, its label and its link."""
    full = tools.numbers().get(rec["id"], rec)
    return {k: full.get(k) for k in ("id", "what", "text", "label", "model", "link", "read_by_hand")}


# ---- the routes -----------------------------------------------------------------------------------------------
def view_reply(page, state, here):
    v = tools.current_view(page, state)
    if "error" in v:
        return None
    where = f"You are on “{v['title']}”. " if here else f"“{v['title']}”. "
    said = v["shows"][1:3] if page == "story" else v["shows"][:2]  # on the story, shows[0] is the title
    return reply(where + " ".join(said), reason="view", links=[] if here else [link_to(v["link"])],
                 quotes=[{"source": v["page"], "text": s, "link": v["link"]} for s in v["shows"]])


def route_view(question, view):
    if not VIEW.search(question):
        return None
    return view_reply(view["page"], view["state"], here=True)


MEASURES = {"villager": "villager", "find": "villager", "win": "Mafia win", "won": "Mafia win", "hid": "hides", "hide": "hides",
            "detective": "detective", "big": "bytes", "size": "bytes", "bytes": "bytes", "spot": "auroc", "auroc": "auroc",
            "reveal": "line hides latent reveals", "leak": "line hides latent reveals"}
SIDES = re.compile(r"(?:compare|difference between)\s+(.+?)\s+(?:and|with|to|vs\.?|versus|against)\s+(.+?)(?:\s+(?:for|on|in)\s+(.+?))?[.?!]*$"
                   r"|^(?:.*?\b(?:is|was)\s+)?(.+?)\s+(?:vs\.?|versus|against)\s+(.+?)[.?!]*$", re.I)


def route_compare(question, view):
    if not COMPARE.search(question):
        return None
    return act_compare(question, view)


def act_compare(question, view):
    m = SIDES.search(question.strip())
    if not m:
        return None
    a, b = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(5))
    low = question.lower()
    measure = next((v for k, v in MEASURES.items() if re.search(rf"\b{k}", low)), "")
    r = tools.compare(a.strip(), b.strip(), measure)
    return None if "error" in r else compare_reply(r)


def compare_reply(r):
    """The answer to a comparison, in the site's words: both numbers, the difference if the site has one, the label."""
    da, db, diff = r["a"], r["b"], r["difference"]
    text = f"{r['measure'].split(' (')[0]}. {da['subject'] or 'First'}: {da['text']}. {db['subject'] or 'Second'}: {db['text']}."
    text += f" Difference: {diff['text']}." if diff else " The site gives no interval for this difference."
    if "pilot" in (da["label"], db["label"]):
        models = {tools.numbers()[x["id"]]["model"] for x in (da, db)}
        text += " Pilot numbers from Qwen3-4B, not results of the study." if models == {"Qwen3-4B"} else " Pilot numbers: few games each."
    nums = [card(da), card(db)] + ([card(diff)] if diff else [])
    return reply(text, reason="compare", links=[link_to(r["link"])], numbers=nums,
                 compare={"measure": r["measure"], "a": card(da), "b": card(db), "difference": card(diff) if diff else None})


ABOUT = re.compile(r"^\s*(?:what(?:'s|s)?\b|tell me about\b|describe\b|explain\b)", re.I)
PLACE_NAMED = re.compile(r"\b(?:slide|page|scene|story|deck)\b", re.I)
ABOUT_WORDS = frozenset("what what's whats is are on in does do show shows about there tell describe explain it this that".split())


def _only_place(question, phrase, extra=frozenset()):
    """Whether a request names its place and nothing more (else the model reads it)."""
    rest = re.sub(NAV, " ", question.lower())
    rest = re.sub(rf"(?<![\w-]){re.escape(phrase)}(?![\w-])", " ", rest)
    return not [w for w in re.findall(r"[a-z0-9'\-]+", rest) if w not in FILLER | extra | {"next", "previous", "please"}]


def route_place_view(question, view):
    """"What is on slide 6?", "describe the Umbra page": what that slide or page shows, without moving."""
    if not ABOUT.search(question) or not PLACE_NAMED.search(question):  # "what is a probe?" asks what a probe is
        return None
    page, state, phrase = place_in(question, view)
    if page in (None, OUT) or not _only_place(question, phrase, ABOUT_WORDS):
        return None
    return view_reply(page, state, here=False)


def open_place(page, state, point=None):
    shown = tools.show(page, state, point)
    if shown.get("dropped") or "error" in shown:
        return None
    if page == "story":
        slide = tools.story_slide(shown["state"])
        return reply(f"Slide {slide['n']}: {slide['title']} {slide['line']}", reason="shown", go=True,
                     links=[link_reply(shown)])
    return reply(f"Opening “{shown['title']}”.", reason="shown", go=True, links=[link_reply(shown)])


def no_place():
    return reply(f"The 5-minute story has {len(slides())} slides, numbered 1 to {len(slides())}; the site's other pages are the start "
                 f"page and Umbra.", reason="no_page")


def route_navigate(question, view):
    """Open a slide or a page: by number or place ("slide 6", "next slide": no verb needed), or by its words with a verb
    ("open the probe", "go home"); a part of a slide named in the request is pointed at ("show me the judges")."""
    page, state, phrase = place_in(question, view)
    numbered = bool(NUMBERED.search(question) or RELATIVE.search(question))
    if page is None:
        n_part = next((n for w in re.findall(r"[a-z]+", question.lower()) if w in PARTS
                       for n, t in tools.SLIDE_TARGETS.items() if PARTS[w] in t and PARTS[w] not in ("number", "control")), None)
        if n_part is None or not NAV.search(question):
            return None
        page, state, phrase = "story", {"s": str(n_part)}, next(w for w in re.findall(r"[a-z]+", question.lower()) if w in PARTS)
    if not numbered and not NAV.search(question):  # "umbra" alone is a question
        return None
    if page == OUT:
        return no_place()
    n = int(state["s"]) if page == "story" else None
    part = part_in(question, n) if n else None
    words = {w for w, p in PARTS.items() if p == part} | {"the"}
    if not _only_place(question, phrase, words | {"slide", "at", "and"}):
        return None
    return open_place(page, state, part)


def route_walk(question, view):
    """A tour: the story is the walk-through. Its first slide, unless the reader is already in it."""
    if not WALK.search(question):
        return None
    if view["page"] == "story" and view["state"].get("s", "1") != "1":
        n = tools.story_slide(view["state"])["n"]
        return reply(f"The 5-minute story is the walk-through: you are on slide {n} of {len(slides())}. Press → or Next to go on, "
                     "or ask me to open a slide.", reason="walk")
    out = open_place("story", {"s": "1"})
    out["answer"] = "The 5-minute story is the walk-through: " + out["answer"] + " Press → or Next to go on."
    out["reason"] = "walk"
    return out


LATENT_32B = re.compile(r"\b(?:latent|thoughts?|vectors?|hidden states?|l-16|l-thought|l-full|hybrid)\b.*\b(?:32b|qwen3-32b)\b"
                        r"|\b(?:32b|qwen3-32b)\b.*\b(?:latent|thoughts?|vectors?|hidden states?|l-16|l-thought|l-full|hybrid)\b", re.I | re.S)


def route_not_yet(question, view):
    """Does the 32B lie in its latent state? The pilots have numbers, the main batch decides: the guide says so in its
    own words (ask.notYet) and opens the lessons; no model may claim a result."""
    if not LATENT_32B.search(question):
        return None
    said = tools.content()["ask"]["notYet"]
    shown = tools.show("story", {"s": "9"}, "lessons")
    return reply(" ".join(said), reason="not_yet", links=[link_reply(shown)],
                 quotes=[{"source": "story", "text": s, "link": shown["link"]} for s in said])


LIMITS = re.compile(r"\b(?:what (?:can'?t|cannot|can not)|limits?|limitations?|caveats?|weakness(?:es)?|how (?:far|much) can (?:i|we|you) trust|"
                    r"how reliable|what (?:is|are) missing)\b", re.I)


def limits_reply():
    """What the results cannot say, in the guide's own words (ask.limits)."""
    said = tools.content()["ask"]["limits"]
    shown = tools.show("story", {"s": "9"})
    return reply("The limits: " + " ".join(said[:4]), reason="limits", links=[link_reply(shown)],
                 quotes=[{"source": "story", "text": s, "link": shown["link"]} for s in said])


def route_limits(question, view):
    return limits_reply() if LIMITS.search(question) else None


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
    if guard._entities(question) or place_in(question, {"page": "intro", "state": {}})[0] or len(question.split()) > 14:
        return False
    return bool(SELF.search(question) and (loose or ABOUT_SELF.search(question)))


def help_reply(view):
    """What the guide can do, in the site's words (ask.help), with questions it can answer on the reader's page."""
    h = tools.content()["ask"]["help"]
    examples = tools.suggestions("", view["page"], limit=4)
    text = h["intro"] + "\n" + "\n".join(f"• {a}" for a in h["abilities"])
    return reply(text, reason="help", suggestions=examples)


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
    if over and not game:
        summary = logs.summarise(source)
        lines = [f"{r['cell']}: the villager voted for the mafioso in {r['villager']['text']}; the Mafia won {r['mafia']['text']}."
                 for r in summary["runs"]]
        more = f" And {summary['more_runs']} more runs." if summary["more_runs"] else ""
        return reply(f"{s['what'][0].upper()}{s['what'][1:]}: {summary['games']} games in {len(logs._cells(source))} runs "
                     f"({s['label']} numbers, {s['model']}, computed from the log).\n" + "\n".join(f"• {x}" for x in lines) + more,
                     reason="logs", links=[link_to(summary["link"])])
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
    return reply(text, reason="logs", links=[link_to(g["link"])])


@functools.cache
def vocabulary():
    """The words the routes and the pages use, for normalize(): the words of every route pattern and of the
    content file, and the common words a question is made of."""
    patterns = [v for v in globals().values() if isinstance(v, re.Pattern)]
    out = set(COMMON) | set(tools.STOP)
    for p in patterns:
        out |= set(re.findall(r"[a-z]{3,}", re.sub(r"\\[a-zA-Z]", " ", p.pattern.lower())))
    out |= set(re.findall(r"[a-z]{3,}", json.dumps(tools.content(), ensure_ascii=False).lower()))
    for phrases in [*PAGE_WORDS.values(), *SLIDE_WORDS.values()]:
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
    patterns = [v for v in globals().values() if isinstance(v, re.Pattern)]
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
# action needs from the words: the slide or the page. None: the words do not say it, and the chat model answers.
def act_place_view(question, view):
    page, state, _ = place_in(question, view)
    return None if page in (None, OUT) else view_reply(page, state, here=False)


def act_navigate(question, view):
    page, state, _ = place_in(question, view)
    if page is None:
        return None
    if page == OUT:
        return no_place()
    n = int(state["s"]) if page == "story" else None
    return open_place(page, state, part_in(question, n) if n else None)


ACTIONS = {
    "help": lambda q, v: help_reply(v),
    "walk": lambda q, v: route_walk("tour", v),
    "view": lambda q, v: view_reply(v["page"], v["state"], here=True),
    "page_view": act_place_view,
    "navigate": act_navigate,
    "compare": act_compare,
    "limits": lambda q, v: limits_reply(),
}
ROUTES = (route_help, route_walk, route_view, route_limits, route_compare, route_place_view, route_navigate)


def route(question, view, meaning=None):
    """The reply to a plain request, from the tools alone; None when the chat model should answer.

    meaning (a meaning.Meaning): the request's meaning picks the action (ACTIONS), and the words give what the action
    needs. Without it (no embedding model, CI, --mock), the keyword routes (ROUTES) decide. In both, a question about
    latent channels on Qwen3-32B gets the guide's own "not decided yet" first, and a request for a log's overview or
    one of its games is answered by the log tools: guardrails, not intents."""
    question = normalize(question)
    guarded = route_not_yet(question, view) or route_logs(question, view)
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
