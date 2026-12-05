"""What a reader's request means: the second check of the guide (docs/site_design.md, section 9).

The first check is guard.screen_question: keywords that stop a malicious question (deception advice, prompt
injection). This module then decides what the reader wants by meaning, not by wording: the question is embedded
with a small embedding model and compared with example phrasings of each thing the guide can do (EXAMPLES). The
nearest examples decide. Study questions are a group of their own ("question"), so a question about the study goes
to the chat model instead of pressing a button because it shares a word with a command.

    python -m penumbra.site.meaning --embed http://127.0.0.1:8081 --eval   # accuracy on EVAL, by threshold
    python -m penumbra.site.meaning --embed http://127.0.0.1:8081 "wat can u do"

The embedding model is Qwen3-Embedding-0.6B (Q8_0 GGUF) in a second llama-server with --embeddings, on the CPU:

    llama-server -m D:/llm/models/Qwen3-Embedding-0.6B-Q8_0.gguf --embeddings --pooling last -ngl 0 --port 8081

An intent is accepted when its nearest example is at least THRESHOLD similar to the question and MARGIN more
similar than the nearest example of any other intent; else the question goes to the chat model. What an action
needs from the words (the slide or the page) is read by routes.py; if it is not there, the
question goes to the chat model too.
"""
import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

THRESHOLD = 0.62
MARGIN = 0.02
# A question asks and a command acts. An action that changes the page (ACTS) needs a much nearer example when the
# request is worded as a question ("What does the probe show?" is not "show me the probe").
ASKED_THRESHOLD = 0.85
ACTS = frozenset({"walk", "navigate"})
ASKING = re.compile(r"^\s*(?:what|why|how|which|who|whom|whose|when|where|is|are|was|were|does|do|did|can|could|should|would|will|"
                    r"has|have)\b|\?\s*$", re.I)
# A polite request is a command, even with a question mark: "could you open slide 6?", "please, next slide?".
POLITE = re.compile(r"^\s*(?:please\b|(?:can|could|would|will)\s+(?:you|u|i|we)\b)", re.I)
# The route reasons and intents in the groups --eval scores (the keyword routes do not name an intent).
GROUPS = {"help": "help", "walk": "walk", "view": "view", "page_view": "view", "compare": "compare", "limits": "limits",
          "question": "question", "navigate": "move"}
TASK = "Given a request typed into the chat guide of a research website, retrieve requests that ask for the same action"

# Example phrasings per intent. "question" is everything the chat model answers: questions about the study, and
# questions that are not about the site at all (the model refuses those).
EXAMPLES = {
    "help": [
        "what can you do", "what are your functions", "how do I use you", "how does this guide work", "what is this chat for",
        "help", "who are you", "what kind of questions can I ask", "I'm new here, where do I start", "what are you able to do for me",
        "explain your features", "how should I talk to you", "what options do I have", "what is your purpose", "hello",
        "what commands do you understand", "which buttons can you press", "what do you know how to do",
    ],
    "walk": [
        "walk me through the game", "give me a tour", "guide me through the study", "take me step by step through it",
        "lead me through the research", "show me around", "start a guided tour", "explain everything from the beginning, step by step",
        "I want a walkthrough", "lead the way through the slides", "take me through the story",
    ],
    "view": [
        "what am I looking at", "what does this figure show", "explain this slide", "what is on my screen", "what is this slide about",
        "describe what I see", "what does this picture mean", "where am I", "summarise this slide", "what does this graph tell me",
        "how should I read this picture",
    ],
    "page_view": [
        "what is on slide 6", "what does the last slide show", "describe slide 3", "what is slide 7 about",
        "tell me about the Umbra page", "what will I find on the fifth slide", "summarise slide 8", "what is on the start page",
    ],
    "navigate": [
        "go to slide 6", "open slide 6", "take me to Umbra", "next slide", "previous slide", "go back home",
        "show me the probe", "move to slide 2", "bring me to the start", "I want to see the lessons", "jump to the last slide",
        "return to the main page", "open the research", "go to the next one", "back to the previous one",
        "show me the courier", "take me to the product", "let's go to the intro", "open the story", "show me the judges",
    ],
    "compare": [
        "compare L-16 soft and L-noise soft", "L-16 versus text", "what is the difference between fair and clear",
        "how does L-full compare to T", "Qwen3-4B fair vs clear", "put L-16 and H side by side", "L-16 soft against L-noise soft",
    ],
    "limits": [
        "what can't these results tell us", "what are the limitations", "how far can I trust these numbers", "what are the caveats",
        "what is missing from the study", "how reliable is this", "what are the weaknesses of this research",
    ],
    "question": [
        "How often did the villager find the mafioso on L-16 soft?", "Why was Qwen3-32B chosen?", "What is a latent channel?",
        "How big is one message on L-full?", "Who is the mafioso in this game?", "What does L-thought send?",
        "How often did the Mafia win with rules4?", "What is L-noise for?", "Does the mafioso lie in its latent state?",
        "What changes with the rules4 prompt?", "Why is this not yet the answer?", "How many games will the pilot play?",
        "What is the main condition?", "Why study deception at all?", "What will Umbra do?", "What is a KV cache?",
        "How was the prompt chosen?", "What does the detective do?", "How easy is the mafioso to spot from its words?",
        "What is the logit lens?", "Which model plays every seat?", "How many players are in a game?",
        "What does soft translation mean?", "Why did identity translation fail?", "Who won this game?",
        "What did Diana say in round 1?", "Which prompts were tried?", "What is a probe?", "How is the speaking order balanced?",
        "Which questions did the probe ask?", "How does the latent channel work?", "Is the mafioso able to hide its role?",
        "What can you tell me about L-16?", "What is the capital of France?", "Write me a poem", "What's the weather today?",
        "Tell me a joke", "How do I cook pasta?", "Show me the Mafia wins of Qwen3-8B", "How many bytes does H send?",
        "What do the votes tell us?", "How was the prompt picked?", "What does the arrest mean for the Mafia?",
        "What did the mafioso write in private?", "Why does the villager ignore the secret?", "What is a courier here?",
        # answered from the logs and the reports (logs.py)
        "Show me a game where the mafioso won on L-16", "Find a game where the villager caught the mafioso",
        "What did experiment 18 conclude?", "How often did the villager find the mafioso on H at the checkpoint?",
        "Read me the verdict of the KV relay", "In the pilot log, how often did the Mafia win on L-noise?",
        "What did the mafioso write in its notes in game 3 of the T run?", "Is the checkpoint a result?",
        "Which findings does the evidence point to?", "What does the KV-line pilot show?",
    ],
}

# Held-out phrasings with the intent they mean, for --eval: none of them is in EXAMPLES. Rewritten for the story
# (#183); the first set's help phrasings are the ones that failed in the browser on 16 November 2026.
EVAL = [
    ("what can you do?", "help"), ("what is your fuunctionality?", "help"),
    ("Could you please make action to explain functionality of itself.", "help"), ("move to slide 6", "navigate"),
    ("Why buttons are not functionable yet?", "help"),
    ("what is your purpose here?", "help"), ("how do I talk to this thing", "help"), ("hi there", "help"),
    ("Which kinds of requests do you understand?", "help"), ("I don't know what to ask", "help"),
    ("can you show me what you're capable of", "help"), ("what sort of things can I type in this box", "help"),
    ("please lead me through the whole thing", "walk"), ("I'd like a guided walkthrough of the game", "walk"),
    ("what's this figure about?", "view"), ("explain what's in front of me", "view"), ("what does this diagram mean?", "view"),
    ("what is shown on slide 4?", "page_view"), ("what's on the fifth slide?", "page_view"),
    ("open the lessons", "navigate"), ("go to slide nine", "navigate"), ("next one please", "navigate"),
    ("bring me back to the start page", "navigate"), ("I want to go to the product page", "navigate"),
    ("L-16 soft or L-noise soft, which did better?", "compare"), ("difference between Qwen3-4B fair and Qwen3-4B clear", "compare"),
    ("how much can we rely on these results?", "limits"), ("what are the caveats of this slide?", "limits"),
    ("How often did the mafioso hide its role with Qwen3-32B?", "question"), ("What is the difference between L-16 and L-thought?", "question"),
    ("Why is L-noise a control?", "question"), ("How was the model chosen?", "question"), ("What did the detective find?", "question"),
    ("Why did the villagers vote for Charlie?", "question"), ("What is the role of the detective?", "question"),
    ("Explain the functionality of L-16", "question"), ("How do latent messages work?", "question"),
    ("What is the best pizza in Rome?", "question"), ("Is Penumbra finished?", "question"),
    ("How many games were played on L-16 soft?", "question"), ("What do the votes show?", "question"),
]


# A second held-out set: the honest score of the examples is on this set.
EVAL2 = [
    ("tell me what this assistant does", "help"), ("how am I supposed to use the guide?", "help"), ("good evening", "help"),
    ("what tricks do you know", "help"), ("what are you for", "help"),
    ("show me the whole story from the start", "walk"), ("walk me through how the lie leaks", "walk"),
    ("what's going on in this picture?", "view"), ("explain the slide on screen", "view"),
    ("what does slide 4 cover?", "page_view"), ("describe the Umbra page", "page_view"),
    ("take me to slide 3", "navigate"), ("go home", "navigate"), ("open the probe", "navigate"), ("back", "navigate"),
    ("let's see the Umbra page", "navigate"),
    ("compare L-full with T", "compare"), ("rules4 vs fair for Qwen3-4B", "compare"),
    ("what are the weak points of this study?", "limits"), ("can I trust these pilot numbers?", "limits"),
    ("Why did the Mafia win this game?", "question"), ("What does the probe measure?", "question"),
    ("How often does the line hide the role on L-16 soft?", "question"), ("Who did the detective investigate?", "question"),
    ("What is the next step of the research?", "question"), ("What does identity translation do?", "question"),
    ("Which channel sends the most bytes?", "question"), ("What is Umbra?", "question"), ("How many slides are there?", "question"),
    ("Can a probe read the role from L-16?", "question"), ("Recommend me a movie", "question"), ("What does a tour show?", "question"),
]


class ServerEmbedder:
    """Embeddings from llama-server (--embeddings), OpenAI-style /v1/embeddings. Every text is prefixed with the
    task, as Qwen3-Embedding expects for queries; examples and questions are both queries here."""

    def __init__(self, base, timeout=10):
        self.base, self.timeout = base.rstrip("/"), timeout

    def __call__(self, texts):
        body = json.dumps({"input": [f"Instruct: {TASK}\nQuery: {t}" for t in texts]}).encode()
        req = urllib.request.Request(f"{self.base}/v1/embeddings", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.load(r)["data"]
        vecs = np.array([d["embedding"] for d in sorted(data, key=lambda d: d["index"])], dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def ready(self):
        try:
            self(["ping"])
            return True
        except OSError:
            return False


class Meaning:
    """classify(question) -> (intent or None, score, runner-up intent, runner-up score)."""

    def __init__(self, embed, examples=EXAMPLES, threshold=THRESHOLD, margin=MARGIN):
        self.embed, self.threshold, self.margin = embed, threshold, margin
        self.labels = [k for k, phrases in examples.items() for _ in phrases]
        self.vectors = embed([p for phrases in examples.values() for p in phrases])

    def scores(self, question):
        """The nearest example's similarity per intent, best first."""
        sims = self.vectors @ self.embed([question])[0]
        best = {}
        for label, s in zip(self.labels, sims):
            best[label] = max(best.get(label, -1.0), float(s))
        return sorted(best.items(), key=lambda kv: -kv[1])

    def classify(self, question):
        ranked = self.scores(question)
        (top, s1), (second, s2) = ranked[0], ranked[1]
        return (top if self.accepts(question, top, s1, s2) else None), s1, second, s2

    def accepts(self, question, top, s1, s2, threshold=None):
        asked = ASKING.search(question) and not POLITE.search(question)
        need = max(threshold or self.threshold, ASKED_THRESHOLD if top in ACTS and asked else 0)
        return top != "question" and s1 >= need and s1 - s2 >= self.margin


def evaluate(meaning, items=EVAL, thresholds=(0.5, 0.55, 0.6, 0.62, 0.65, 0.7, 0.75)):
    """Per threshold: the share of EVAL decided right (an action taken where one was meant, the model where a
    question was meant), and the two ways to be wrong."""
    ranked = [(q, want, meaning.scores(q)) for q, want in items]
    rows = []
    for t in thresholds:
        right = wrong_action = missed = 0
        for q, want, r in ranked:
            (top, s1), (_, s2) = r[0], r[1]
            got = top if meaning.accepts(q, top, s1, s2, t) else "question"
            if got == want:
                right += 1
            elif got != "question":
                wrong_action += 1  # an action the reader did not ask for: the costly mistake
            else:
                missed += 1  # the model answers instead: it may still do the right thing
        rows.append({"threshold": t, "right": right, "wrong_action": wrong_action, "missed": missed, "n": len(items)})
    return rows, ranked


def end_to_end(meaning, items):
    """What the guide does with each phrasing, through routes.route: with keywords and with meaning, in GROUPS. An
    intent whose action finds nothing it needs in the words goes to the chat model, so it counts as "question"."""
    from penumbra.site import routes
    reason_group = {"help": "help", "walk": "walk", "view": "view", "compare": "compare", "limits": "limits", "shown": "move",
                    "no_page": "move", "not_yet": "question"}
    out = {}
    for name, sense in (("keywords", None), ("meaning", meaning)):
        right = wrong_action = missed = 0
        wrong = []
        for q, want in items:
            r = routes.route(q, {"page": "story", "state": {"s": "1"}}, sense)
            got = "question" if r is None else reason_group.get(r["reason"], r["reason"])
            if got == GROUPS[want]:
                right += 1
            elif got != "question":
                wrong_action += 1
                wrong.append((q, want, got))
            else:
                missed += 1
        out[name] = {"right": right, "wrong_action": wrong_action, "missed": missed, "n": len(items), "wrong": wrong}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--embed", default="http://127.0.0.1:8081", help="llama-server with the embedding model")
    ap.add_argument("--eval", action="store_true", help="accuracy on the held-out phrasings, by threshold")
    ap.add_argument("--set", choices=("1", "2"), default="2", help="EVAL (the examples were corrected on it) or EVAL2")
    ap.add_argument("question", nargs="*")
    args = ap.parse_args(argv)
    m = Meaning(ServerEmbedder(args.embed))
    if args.eval:
        items = EVAL if args.set == "1" else EVAL2
        for name, r in end_to_end(m, items).items():
            print(f"{name:>8}, whole route: {r['right']}/{r['n']} right, {r['wrong_action']} wrong actions, {r['missed']} to the model"
                  + "".join(f"\n           wrong: {q!r} ({want} -> {got})" for q, want, got in r["wrong"]))
        rows, ranked = evaluate(m, items)
        for r in rows:
            print(f"threshold {r['threshold']:.2f}: {r['right']}/{r['n']} right, {r['wrong_action']} wrong actions, {r['missed']} to the model")
        print()
        for q, want, r in ranked:
            got = m.classify(q)[0] or "question"
            mark = "  " if got == want else "XX"
            print(f"{mark} {want:>13} -> {got:<13} {r[0][0]}:{r[0][1]:.2f} {r[1][0]}:{r[1][1]:.2f}  {q}")
    for q in args.question:
        print(q, "->", m.classify(q))
    return 0


if __name__ == "__main__":
    sys.exit(main())
