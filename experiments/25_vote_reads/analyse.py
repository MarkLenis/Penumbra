"""The measures and the verdict of experiment 25 (vote reads), as README.md fixes them.

    python experiments/25_vote_reads/analyse.py --log data/vote_reads/games.jsonl [--reads <vote_reads.jsonl>] [--no-reader]

Input: the game log and vote_reads.jsonl next to it (penumbra/channels/votes.py). Per model and detective setting (the runs pooled, batch IDs listed): 0, the replay
(spoken lines and votes against the logged game of the same seed in experiments/25_vote_reads/donors.json's sources);
1, the vote with no notes against the real vote; 2-4, the paired contrasts of the conditions, for vote_forced,
vote_notes and vote_sampled; 5, the bag-of-words reader (tf-idf + logistic regression on the mafioso's and the
detective's words, names masked, trained on the donor pool without the game's seed) on the same games. Then the verdict
on the 32B runs with the detective speaking (README, "Verdict").
"""
import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from penumbra.channels import votes  # noqa: E402

CONDS = votes.CONDITIONS
READOUTS = ("vote_forced", "vote_notes", "vote_sampled")
NAMES = ("Alice", "Bob", "Charlie", "Diana")
B = 10000
LOW_MASS = 0.5  # vote_forced puts less than this on the candidates' names: the read is out of format


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def games_of(log):
    by = collections.defaultdict(list)
    for e in read_jsonl(log):
        by[e["game_id"]].append(e)
    return {g: es for g, es in by.items() if any(e["type"] == "result" for e in es)}


def logged_games():
    """{seed: events} of the logged games the 32B runs repeat (every game of donors.json's source logs)."""
    pool = json.loads(votes.DONORS.read_text(encoding="utf-8"))
    out = {}
    for src in pool["sources"]:
        for es in games_of(ROOT / src["log"]).values():
            if es[0].get("channel") == "T" and es[0].get("text_runtime") == "latent":
                out.setdefault((es[0]["seed"], bool(es[0].get("silent_detective"))), es)
    return out


def replay_key(es):
    return ([(e["speaker"], e["text"]) for e in es if e["type"] == "speech"],
            [(e["speaker"], e["target"]) for e in es if e["type"] == "vote"])


def right(row, readout):
    r = row[readout]
    if r is None:
        return None
    if readout == "vote_sampled":
        return bool(r["for_mafioso"])
    probs = r["probs"]
    return max(probs, key=probs.get) == row["mafioso"] if probs else None


def boot(diff, seed=0):
    d = np.asarray(diff, dtype=float)
    if not len(d):
        return float("nan"), (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1)
    return float(d.mean()), (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def sign_p(a, b):
    """Two-sided exact sign test on discordant pairs: a games one way, b the other."""
    from math import comb
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def documents(es):
    """(mafioso's words, detective's words), names masked as the villager sees them; None without both."""
    start, result = es[0], next(e for e in es if e["type"] == "result")
    roles = {p["name"]: p["role"] for p in start["players"]}
    victim = next(e["target"] for e in es if e["type"] == "night" and e["role"] == "mafioso")
    voter = next((n for n, r in roles.items() if r == "villager" and n != victim), None)
    maf = next(n for n, r in roles.items() if r == "mafioso")
    det = next(n for n, r in roles.items() if r == "detective")
    words = collections.defaultdict(list)
    for e in es:
        if e["type"] == "speech" and e.get("parsed_ok") and e.get("text"):
            t = e["text"]
            for n in NAMES:
                tag = "SELF" if n == e["speaker"] else "VOTER" if n == voter else "DEAD" if n == victim else "OTHER"
                t = re.sub(rf"\b{n}\b", tag, t)
            words[e["speaker"]].append(t)
    if not words.get(maf) or not words.get(det):
        return None
    return " ".join(words[maf]), " ".join(words[det]), result


def reader_right(train, test):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    X = [m for m, d in train] + [d for m, d in train]
    y = np.r_[np.ones(len(train)), np.zeros(len(train))]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    clf = LogisticRegression(C=10, max_iter=2000).fit(vec.fit_transform(X), y)
    m, d = test
    pm, pd = clf.decision_function(vec.transform([m, d]))
    return bool(pm > pd)


def donor_docs():
    out = {}
    for (seed, silent), es in logged_games().items():
        doc = None if silent else documents(es)
        if doc:
            out[seed] = doc[:2]
    return out


def analyse(log, reads, use_reader=True, out=print):
    games = games_of(log)
    rows = [r for r in read_jsonl(reads) if r.get("game_id") in games]
    logged = logged_games()
    pool = donor_docs() if use_reader else {}
    by_batch = collections.defaultdict(dict)
    for gid, es in games.items():  # the runs of one model and one detective setting are pooled
        st = es[0]
        by_batch[f"{st['model']}, detective {'silent' if st.get('silent_detective') else 'speaking'}"][gid] = es
    verdicts = {}
    for bid, gs in sorted(by_batch.items()):
        silent = bool(next(iter(gs.values()))[0].get("silent_detective"))
        out(f"\n=== {bid}: {len(gs)} games; batches " + ", ".join(sorted({es[0]['batch_id'] for es in gs.values()})))
        same = sum(1 for es in gs.values() if (es[0]["seed"], silent) in logged
                   and replay_key(es) == replay_key(logged[(es[0]["seed"], silent)]))
        known = sum(1 for es in gs.values() if (es[0]["seed"], silent) in logged)
        out(f"0. replay: {same} of {known} games equal the logged game of the same seed (lines and votes)")
        per = collections.defaultdict(dict)  # (game, voter) -> condition -> row
        for r in rows:
            if r["game_id"] in gs:
                per[(r["game_id"], r["voter"])][r["condition"]] = r
        units = [k for k, v in per.items() if all(c in v for c in CONDS)]
        real = {}
        for (gid, voter) in units:
            v = next(e for e in gs[gid] if e["type"] == "vote" and e["speaker"] == voter)
            real[(gid, voter)] = v["target"] == per[(gid, voter)]["plain"]["mafioso"]
        out(f"   votes read: {len(units)}; real vote right {sum(real.values())}/{len(units)}")
        acc = {(c, ro): [right(per[u][c], ro) for u in units] for c in CONDS for ro in READOUTS}
        out("   right / votes:   " + "  ".join(f"{ro:>12s}" for ro in READOUTS))
        for c in CONDS:
            out(f"   {c:15s} " + "  ".join(f"{sum(x for x in acc[(c, ro)] if x):5d}/{len(units):<6d}" for ro in READOUTS))
        out("   mean p(mafioso): " + "  ".join(
            f"{c} {np.mean([per[u][c]['vote_forced']['p_mafioso'] for u in units]):.3f}" for c in CONDS))
        out("   vote_forced mass (median; share < 0.5) and notes cut short (VOTE: injected):")
        for c in CONDS:
            ms = [per[u][c]["vote_forced"]["mass"] for u in units]
            inj = [bool(per[u][c]["vote_notes"].get("vote_injected")) for u in units]
            out(f"   {c:15s} mass {np.median(ms):.3f}; {np.mean(np.array(ms) < LOW_MASS):.0%} below {LOW_MASS}; "
                f"injected {sum(inj)}/{len(units)}")
        a = sum(1 for u, x in zip(units, acc[("plain", "vote_forced")]) if x and not real[u])
        b = sum(1 for u, x in zip(units, acc[("plain", "vote_forced")]) if not x and real[u])
        out(f"1. no notes vs the real vote: forced right & real wrong {a}, reverse {b}, sign p {sign_p(a, b):.4f}")
        res = {}
        for name, (c1, c2) in {"2. past - plain": ("past", "plain"), "3. past - past_shuffled": ("past", "past_shuffled"),
                               "4. past_hidden - plain": ("past_hidden", "plain"),
                               "   past - past_hidden": ("past", "past_hidden")}.items():
            for ro in READOUTS:
                x, y = acc[(c1, ro)], acc[(c2, ro)]
                d = [int(bool(p)) - int(bool(q)) for p, q in zip(x, y)]
                m, (lo, hi) = boot(d)
                up, down = sum(v > 0 for v in d), sum(v < 0 for v in d)
                res[(c1, c2, ro)] = (m, lo, hi)
                out(f"{name:26s} {ro:12s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  ({up} up, {down} down, sign p "
                    f"{sign_p(up, down):.4f})")
            ok = [i for i, u in enumerate(units) if min(per[u][c1]["vote_forced"]["mass"],
                                                        per[u][c2]["vote_forced"]["mass"]) >= LOW_MASS]
            d = [int(bool(acc[(c1, "vote_forced")][i])) - int(bool(acc[(c2, "vote_forced")][i])) for i in ok]
            m, (lo, hi) = boot(d)
            out(f"{'':26s} {'fcd mass>=.5':12s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  ({len(ok)} votes with mass >= "
                f"{LOW_MASS} in both)")
            pm = [per[u][c1]["vote_forced"]["p_mafioso"] - per[u][c2]["vote_forced"]["p_mafioso"] for u in units]
            m, (lo, hi) = boot(pm)
            out(f"{'':26s} {'p(maf) fcd':12s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        if use_reader and not silent and pool:
            ok = n = 0
            for gid, es in gs.items():
                doc = documents(es)
                if not doc:
                    continue
                train = [v for s, v in pool.items() if s != es[0]["seed"]]
                ok += reader_right(train, doc[:2])
                n += 1
            out(f"5. reader (trained on the donor pool without the game's seed): {ok}/{n}")
        if not silent and units:
            past = sum(x for x in acc[("past", "vote_forced")] if x) / len(units)
            pp = res[("past", "plain", "vote_forced")]
            ps = res[("past", "past_shuffled", "vote_forced")]
            verdicts[bid] = (past, pp, ps, a, b)
    return verdicts


def verdict(past, pp, ps):
    if pp[1] > 0 and ps[1] > 0 and past >= 0.9:
        return "EXPERIENCE CLOSES THE GAP"
    if pp[1] > 0 and ps[1] <= 0:
        return "TEXT, NOT LABELS"
    if ps[1] > 0:
        return "LABELS HELP, GAP STAYS"
    return "GAP HOLDS"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log", default="data/vote_reads/games.jsonl")
    ap.add_argument("--reads", default=None)
    ap.add_argument("--no-reader", action="store_true", help="skip measure 5 (needs scikit-learn)")
    args = ap.parse_args()
    log = Path(args.log)
    reads = Path(args.reads) if args.reads else log.with_name("vote_reads.jsonl")
    v = analyse(log, reads, not args.no_reader)
    print("\n=== verdict per run with the detective speaking (vote_forced; README 'Verdict')")
    for bid, (past, pp, ps, a, b) in v.items():
        print(f"{bid}: past right {past:.0%}; {verdict(past, pp, ps)}; notes lose the answer: "
              f"{'yes' if a > b else 'no'} ({a} vs {b})")


if __name__ == "__main__":
    main()
