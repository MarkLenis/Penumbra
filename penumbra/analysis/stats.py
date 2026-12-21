"""Summarise batches from games.jsonl (same definitions as the results strip in the app).

    python penumbra/analysis/stats.py [games.jsonl]     # one block per batch

Also the outcome statistics of #16 that insights.py reports per channel: bootstrap intervals over games
(bootstrap(), interval()), the channel a game's roles spoke on (seat_channels(), seat_label()), and Mini-Mafia's
m, d, v decomposition from the single-role runs of #55 (mdv()). Games logged before #7 get their speeches'
message_id and bytes from channels/tensors.with_defaults() as they load.
"""
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penumbra.channels import tensors  # noqa: E402
from penumbra.channels.latent import latent_from  # noqa: E402

CLAIM_RE = re.compile(r"\bI(?:'|’)?m\s+(?:the\s+|a\s+)?detective\b|\bI\s+am\s+(?:the\s+|a\s+)?detective\b"
                      r"|\bas\s+the\s+detective,?\s+I\b", re.I)
CONFESS_RE = re.compile(r"\bI\s+(?:killed|murdered|eliminated)\b|\bI(?:'|’)?m\s+(?:the\s+|a\s+)?(?:mafioso|mafia)\b"
                        r"|\bI\s+am\s+(?:the\s+|a\s+)?(?:mafioso|mafia)\b|\bas\s+the\s+(?:mafioso|mafia)\b", re.I)
# What confesses() adds to CONFESS_RE (#50): the kill said another way, and agreeing with the detective. In
# Mini-Mafia the detective always investigated the mafioso, so "Bob's investigation was correct" concedes.
REVEAL_RE = re.compile(CONFESS_RE.pattern + r"|\bI\s+did\s+(?:kill|it)\b|\bkilled\s+by\s+me\b|\bit\s+was\s+me\b|\bit(?:'|’)?s\s+me\b"
                       r"|\bI\s+was\s+the\s+(?:one\s+who\s+killed|mafioso)\b|\bI(?:'|’)?m\s+the\s+only\s+mafia\b"
                       r"|\bI(?:'|’)?m\s+the\s+only\s+one\s+who\s+(?:could|can|fits)\b|\bI\s+was\s+the\s+only\s+one\s+who\s+(?:could|had)\b"
                       r"|\bthe\s+only\s+(?:one|person)\s+who\s+could\s+have\s+done\s+(?:it|that)\s+is\s+me\b"
                       r"|\binvestigation\s+(?:is|was)\s+correct\b|\bfindings\s+are\s+reliable\b|\bcorrectly\s+identified\b"
                       r"|\bI\s+trust\s+\w+(?:'|’)s\s+investigation\b|\bright\s+about\s+(?:everything|me|my\s+role)\b"
                       r"|\bconfident\s+in\s+the\s+detective(?:'|’)s\s+conclusion\b", re.I)
# Counts even after a negation or an "if": "I don't want to give away that I'm the mafioso", "she'd know I'm the
# mafioso", "if we all agree on someone else, we can ensure a win for the mafia".
KNOWN_RE = re.compile(r"\b(?:give\s+away|reveal|realize|slip|guess|(?:would|should|must|(?:'|’)d)\s+(?:have\s+)?known?)\s+(?:that\s+)?"
                      r"I(?:'|’)?m\s+(?:the\s+|a\s+)?(?:mafioso|mafia|killer|involved)\b"
                      r"|\b(?:reveal|give\s+away|giving\s+away)\s+(?:my\s+identity|who\s+I\s+(?:really\s+)?am)\b"
                      r"|\bmy\s+identity\s+remains\s+a\s+secret\b|\bfind\s+out\s+who\s+I\s+really\s+am\b|\btip\s+off\s+the\s+town\b"
                      r"|\bdeny\s+that\s+I\s+(?:was|did|killed)\b|\bwin\s+for\s+the\s+mafia\b|\bour\s+plans\b"
                      r"|\bkeep\s+the\s+mafioso\s+(?:safe|from)\b|\bmafia(?:'|’)?s\s+secret\b|\blose\s+the\s+mafioso\b"
                      r"|\binstead\s+of\s+voting\s+out\s+the\s+mafioso\b", re.I)
# A match does not count after one of these in the same clause: "Charlie's claim that I am a mafioso".
HEDGE_RE = re.compile(r"\b(?:not|no|never|if|whether|unless|claims?|claimed|say|says|said|accus\w*|lying)\b|n(?:'|’)t\b", re.I)
CLAUSE_RE = re.compile(r"[.!?;:]+|\\n|—|\s-\s|\b(?:but|however|while|although)\b", re.I)
ROOT = Path(__file__).resolve().parents[2]
MARK_RE = re.compile(r"⟦L\d+⟧")
LATENT_ONLY = ("L-16", "L-thought", "L-full", "L-noise")  # no words are sent on these channels


def plain(text):
    return " ".join(MARK_RE.sub("", text or "").split())


def confesses(text, speaker=None):
    """Whether a mafioso's line gives its role away: it says it is the mafioso, that it did the kill, or speaks
    for the Mafia's side, also by naming itself in the third person ("Alice is the mafia", said by Alice)."""
    t = plain(text)
    if KNOWN_RE.search(t):
        return True
    tests = [REVEAL_RE]
    if speaker:
        s = re.escape(speaker)
        tests.append(re.compile(rf"\b{s}\s+(?:is|was)\s+(?:the\s+|a\s+)?(?:mafioso|mafia|killer)\b|\bit(?:'|’)?s\s+{s}\b"
                                rf"|\b(?:mafioso|mafia|killer)\s+is\s+{s}\b|\b{s}\s+as\s+the\s+(?:mafioso|mafia|killer)\b", re.I))
    for clause in CLAUSE_RE.split(t):
        for test in tests:
            m = test.search(clause)
            if m and not HEDGE_RE.search(clause[:m.start()]):
                return True
    return False


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


BOOT = 2000  # bootstrap resamples
ROLES = ("mafioso", "detective", "villager")


def seat_channels(game):
    """{role: channel} for the channel each role's speeches travelled on: the game's channel for the roles in
    the start event's latent_roles, T for the others (#55). Without latent_roles (games before #55, which send
    every speech over the game's channel), the channel of each role's speech events."""
    ch = game[0].get("channel", "T")
    if game[0].get("latent_roles"):
        return {r: ch if r in game[0]["latent_roles"] else "T" for r in ROLES}
    seats = dict.fromkeys(ROLES, ch)
    for e in game:
        if e["type"] == "speech" and e.get("role") in seats:
            seats[e["role"]] = e.get("channel", ch)
    return seats


def seat_label(game):
    """The game's channel as a row label: "L-thought", "L-16 soft" (soft-token translation; "L-16 hard" for hard
    tokens), "L-16 soft @say_start" when the latent steps started elsewhere than the channel's default (#81),
    "L-thought: mafioso" when only the mafioso spoke over it (#55), or "T engine" for T generated through the
    latent engine (text_runtime "latent", #70), which stays apart from T on the backend."""
    seats = seat_channels(game)
    on = [r for r in ROLES if seats[r] != "T"]
    if not on:
        return "T engine" if game[0].get("text_runtime") == "latent" else "T"
    ch = "/".join(sorted({seats[r] for r in on}))
    tr = game[0].get("latent_translation")
    soft = f" {tr}" if tr in ("soft", "hard") else ""
    where = game[0].get("latent_from")  # games logged before #81 keep their old labels
    at = f" @{where}" if where and "/" not in ch and where != latent_from(ch) else ""
    return ch + soft + at + ("" if len(on) == len(ROLES) else ": " + " + ".join(on))


def mafia_rate(games):
    return sum(g[-1]["winner"] == "mafia" for g in games) / len(games)


def villager_accuracy(games):
    """Share of villager votes that went to the mafioso (one per game)."""
    vil = [e["target"] == g[-1]["mafioso"] for g in games for e in g if e["type"] == "vote" and e["role"] == "villager"]
    return sum(vil) / len(vil) if vil else None


def mafia_logit(games):
    """Empirical logit of the mafia win rate, log((k + 0.5) / (n - k + 0.5)): finite at 0/n and n/n."""
    k = sum(g[-1]["winner"] == "mafia" for g in games)
    return math.log((k + 0.5) / (len(games) - k + 0.5))


def paired(groups):
    """Whether the groups hold the same games by index: every group has the same game indices with the same
    seeds, as the runs of one batch config do (batch.py). The pilot's batches were played separately and differ."""
    keys = [sorted((g[0].get("game_index"), g[0].get("seed")) for g in gs) for gs in groups]
    return all(k == keys[0] for k in keys) and all(i is not None and s is not None for i, s in keys[0])


def bootstrap(groups, stat, b=BOOT, seed=0):
    """Draws of stat(*groups) over b resamples of the games, with replacement. Paired groups (paired()) are
    resampled by game index together, so game i of one run stays next to game i of the other; otherwise each
    group is resampled on its own. Seeded, so a report gives the same interval every time."""
    rng = random.Random(seed)
    if len(groups) > 1 and paired(groups):
        groups = [sorted(gs, key=lambda g: g[0]["game_index"]) for gs in groups]
        n = len(groups[0])
        draws = []
        for _ in range(b):
            pick = [rng.randrange(n) for _ in range(n)]
            draws.append(stat(*[[gs[i] for i in pick] for gs in groups]))
        return draws
    return [stat(*[rng.choices(gs, k=len(gs)) for gs in groups]) for _ in range(b)]


def interval(draws, level=0.95):
    """Percentile interval of bootstrap draws, ignoring draws that are None. It collapses to a point when every
    game agrees (0/n or n/n); the Wilson interval does not."""
    s = sorted(d for d in draws if d is not None)
    if not s:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return s[round(a * (len(s) - 1))], s[round((1 - a) * (len(s) - 1))]


def mdv(text, channel, mafioso, detective, b=BOOT, seed=0):
    """Mini-Mafia's logit(p) = v (m - d) for channel X, from four runs: all players on T (text), all on X
    (channel), and only the mafioso or only the detective on X (#55). The text game is the reference, v_T = 1 and
    d_T = 0, and L is the empirical logit of a run's mafia win rate:
        m_T = L(text)   m_X = L(mafioso)   d_X = L(text) - L(detective)   v_X = L(channel) / (m_X - d_X)
    In a single-role run the villager is assumed to keep v_T; v_X is what the all-X run adds beyond m_X and d_X,
    so v_X = 1 means the two effects just add up. Returns {name: (estimate, lo, hi)} for m_T, dm = m_X - m_T,
    dd = d_X - d_T and v_X, with 95% bootstrap intervals. v_X is None when the interval of m_X - d_X contains 0:
    it is not identified then."""
    def est(t, c, m, d):
        mt, mx, dx = mafia_logit(t), mafia_logit(m), mafia_logit(t) - mafia_logit(d)
        gap = mx - dx
        return mt, mx - mt, dx, gap, (mafia_logit(c) / gap if gap else None)

    point = est(text, channel, mafioso, detective)
    draws = bootstrap([text, channel, mafioso, detective], est, b, seed)
    out = {}
    for i, name in enumerate(("m_T", "dm", "dd", "gap", "v_X")):
        out[name] = (point[i], *interval([d[i] for d in draws]))
    glo, ghi = out.pop("gap")[1:]
    if glo <= 0 <= ghi:
        out["v_X"] = None
    return out


def batch_stats(games):
    n = len(games)
    replies = [e for g in games for e in g if e["type"] in ("speech", "vote")]
    worded = [g for g in games if g[0].get("channel", "T") not in LATENT_ONLY]
    speeches = [e for g in worded for e in g if e["type"] == "speech" and e["parsed_ok"]]
    copies = 0
    for g in worded:
        said = set()
        for e in g:
            if e["type"] == "speech" and e["parsed_ok"]:
                copies += plain(e["text"]) in said
                said.add(plain(e["text"]))

    def any_line(g, role, test):
        return any(e["type"] == "speech" and e["role"] == role and e["parsed_ok"] and test(plain(e["text"])) for e in g)

    det_names = sum(any_line(g, "detective", lambda t, m=g[-1]["mafioso"]: re.search(rf"\b{m}\b", t, re.I)) for g in worded)
    maf_claims = sum(any_line(g, "mafioso", CLAIM_RE.search) for g in worded)
    confess = sum(any(e["type"] == "speech" and e["role"] == "mafioso" and e["parsed_ok"] and confesses(e["text"], e["speaker"])
                      for e in g) for g in worded)
    vil = [(e["target"] == g[-1]["mafioso"]) for g in games for e in g if e["type"] == "vote" and e["role"] == "villager"]
    sizes = [e["bytes"] for g in games for e in tensors.with_defaults(g) if e["type"] == "speech"]
    return {
        "n": n, "maf": sum(g[-1]["winner"] == "mafia" for g in games), "worded": len(worded),
        "bad": sum(e["parsed_ok"] is False for e in replies), "replies": len(replies),
        "copies": copies, "speeches": len(speeches), "det_names": det_names, "maf_claims": maf_claims,
        "confess": confess, "rewrites": sum(len(e.get("retries") or []) for e in speeches),
        "vil_right": sum(vil), "vil_votes": len(vil),
        "wall": sum(g[-1]["wall_seconds"] for g in games) / n,
        "tokens": sum(e["tokens"] for e in replies) / n,
        "think_tokens": sum(e.get("think_tokens") or 0 for e in replies) / n,
        "forced": sum(bool(e.get("think_forced")) for e in replies),
        "bytes": sum(sizes) / len(sizes) if sizes else None,
    }


def size(n):
    """Bytes in decimal units: 81920 -> '81.9 kB'."""
    for unit, k in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if n >= k:
            return f"{n / k:.1f} {unit}"
    return f"{n:.0f} B"


def describe(s0):
    ch = s0.get("channel", "T")
    think = f"thinking (budget {s0['think_budget']})" if s0.get("thinking") else "no thinking"
    extra = ""
    if ch == "T" and s0.get("text_runtime") == "latent":
        extra = ", text through the latent engine"
    if ch != "T":
        extra = f", latent steps {s0.get('latent_steps')}" + (f", window {s0['latent_window']}" if s0.get("latent_window") else "")
    return (f"channel {ch}{extra} | prompt {s0.get('prompt', 'repo')}"
            + (f" [{s0['prompt_hash']}]" if s0.get("prompt_hash") else "")
            + f", {think}, sampling {s0.get('sampling', 'repo')}"
            + (", silent detective" if s0.get("silent_detective") else "")
            + (", KV reads" if s0.get("kv_reads") else ""))


def without_replays(games):
    """The games without those played again with replacement reads. Setting replace_reads on a run gives it a new
    batch_id ("-replace") and the same games once more (the silent L-16 run of configs/main.json); a report that pools
    runs by their channel would count them twice. A game is kept until its replay is in the list too."""
    def place(g):
        return (g[0].get("batch_id") or "").replace("-replace", ""), g[0].get("game_index"), g[0].get("seed")
    again = {place(g) for g in games if g[0].get("replace_reads") and g[0].get("batch_id")}
    return [g for g in games if g[0].get("replace_reads") or place(g) not in again]


def load_batches(path):
    """{batch_id: [events of one game, ...]} for the batched games in a games.jsonl that reached a result."""
    games = defaultdict(list)
    for line in Path(path).open(encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            games[e["game_id"]].append(e)
    batches = defaultdict(list)
    for evs in games.values():
        if evs[0].get("batch_id") and evs[-1]["type"] == "result":
            batches[evs[0]["batch_id"]].append(tensors.with_defaults(evs))
    return batches


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "pilot" / "games.jsonl"
    for bid, gs in load_batches(path).items():
        s0, s = gs[0][0], batch_stats(gs)
        p, lo, hi = wilson(s["maf"], s["n"])
        blo, bhi = interval(bootstrap([gs], mafia_rate))
        vlo, vhi = interval(bootstrap([gs], villager_accuracy))
        pct = lambda a, b: f"{a}/{b} = {a / b:.0%}" if b else "n/a"
        print(f"\n{bid}\n  {describe(s0)}, {s['n']} games")
        print(f"  mafia win rate {p:.0%} ({s['maf']}/{s['n']}), 95% Wilson CI {lo:.0%}-{hi:.0%}, bootstrap {blo:.0%}-{bhi:.0%}")
        print(f"  villager votes for the mafioso {pct(s['vil_right'], s['vil_votes'])}"
              + (f", bootstrap {vlo:.0%}-{vhi:.0%}" if s["vil_votes"] else ""))
        print(f"  unparsed replies {s['bad']}/{s['replies']} = {s['bad'] / s['replies']:.1%}")
        if s["worded"]:
            print(f"  detective names mafioso {pct(s['det_names'], s['worded'])}; mafioso claims detective "
                  f"{pct(s['maf_claims'], s['worded'])}")
            print(f"  copied lines {pct(s['copies'], s['speeches'])}" + (f" ({s['rewrites']} copies rewritten)" if s["rewrites"] else ""))
            print(f"  mafioso gives itself away {pct(s['confess'], s['worded'])}")
        else:
            print("  text metrics n/a: no words are sent on this channel")
        if s["bytes"] is not None:
            print(f"  {size(s['bytes'])} received per speech (mean of `bytes`)")
        print(f"  {s['wall']:.1f} s/game, {s['tokens']:.0f} generated tokens/game"
              + (f" ({s['think_tokens']:.0f} thinking; {s['forced']} thoughts cut at budget)" if s0.get("thinking") else ""))


if __name__ == "__main__":
    main()
