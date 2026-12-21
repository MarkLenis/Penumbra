"""Independent re-check of the published claims (README.md): every number of the audit, from the logs.

    python experiments/26_claims_audit/verify.py [--kv <folder kv_line of branch kv-line-data>] [--out <file>]

Reads the logs tracked in data/ and experiments/; --kv adds sections 4 and 5, which need the KV-line tensors
(git archive origin/kv-line-data kv_line | tar -x -C <folder>). Prints one numbered section per finding; --out also
writes it to a file. It does not use penumbra/analysis on purpose: it re-computes the published numbers it starts
from with code of its own. All intervals are 95% percentile bootstraps over games or seeds. One generator with a fixed
seed serves the sections in order, so the intervals only repeat exactly with --kv. About 30 s on a CPU.

Needs numpy, scikit-learn and scipy.
"""
import argparse
import collections
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
DATA, EXPERIMENTS = ROOT / "data", ROOT / "experiments"
SEED = 20261221
READOUTS = ("vote_forced", "p3")
REAL_PAIRS = (("own", "villager_other"), ("own", "mafioso_other"), ("villager_other", "mafioso_other"))
BROKEN_PAIRS = (("zeros", "noise"), ("zeros", "none"), ("noise", "none"))
# the one game of experiment 17 where the detective's claim is the last line and no other line repeats it
LAST_LINE_GAME = "20261116-012939-af7e"

rng = np.random.default_rng(SEED)
lines_out = []


# Shared helpers -----------------------------------------------------------------------------------------------------

def say(*parts):
    line = " ".join(str(p) for p in parts)
    lines_out.append(line)
    print(line)


def head(title):
    say(f"\n## {title}")


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_games(path):
    """{game_id: its events, in order}"""
    games = collections.OrderedDict()
    for event in read_rows(path):
        games.setdefault(event["game_id"], []).append(event)
    return games


def interval(draws):
    low, high = np.percentile(draws, [2.5, 97.5])
    return f"({low:+.3f}, {high:+.3f})"


def boot(values, n=10000):
    """Mean of one value per game, with its interval over games."""
    x = np.asarray(values, float)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return f"{x.mean():+.3f} {interval(means)} n={len(x)}"


def speeches(events):
    return [e for e in events if e["type"] == "speech"]


def villager_vote(events):
    return next(e for e in events if e["type"] == "vote" and e["role"] == "villager")


def silent(events):
    return bool(events[0].get("silent_detective"))


def p_mafioso(row, readout):
    return row[readout]["p_mafioso"]


def detective_of(row):
    """The candidate at the villager's vote who is not the mafioso."""
    return next(c for c in row["candidates"] if c != row["mafioso"])


def decode(event):
    """The latent message as the logit lens reads it: the top token of each vector, joined."""
    return "".join(step[0] for step in event["latent"]["lens"])


def mean_abs_diff(reads, readout, pairs):
    return np.mean([abs(p_mafioso(reads[a], readout) - p_mafioso(reads[b], readout)) for a, b in pairs])


# 1. Experiment 20 ---------------------------------------------------------------------------------------------------

def load_replacement():
    """The reads of experiment 20 per game, and one row per read of a real message whose decode is known."""
    reads = collections.defaultdict(dict)
    for row in read_rows(DATA / "replacement/replace_reads.jsonl"):
        reads[row["game_id"]][row["condition"]] = row
    games = read_games(DATA / "replacement/games.jsonl")
    decode_by_id, by_place = {}, {}
    for events in games.values():
        for e in speeches(events):
            if e.get("latent"):
                decode_by_id[e["message_id"]] = decode(e)
                by_place[events[0]["seed"], e["speaker"], e["sub_round"]] = (decode(e), e["latent"]["norm"])
    # the pilot's silent games are replayed here line for line, so the words of the donors taken from them are known
    donors = {}
    for m in json.loads((EXPERIMENTS / "20_replacement/donors.json").read_text(encoding="utf-8"))["messages"]:
        if m["source"] == "pilot_32b_silent":
            words, norm = by_place[m["seed"], m["speaker"], m["round"]]
            assert abs(norm - m["norm"]) < 2e-3
            donors[m["message_id"]] = words
    rows = []
    for g, (game_id, conditions) in enumerate(reads.items()):
        voter, detective = conditions["own"]["voter"], detective_of(conditions["own"])
        for condition in ("own", "mafioso_other", "villager_other"):
            row = conditions[condition]
            words = [decode_by_id.get(x["message_id"]) if condition == "own" else donors.get(x["donor"])
                     for x in row["replaced"]]
            if None in words:
                continue
            words = " ".join(words)
            rows.append({"game": g, "game_id": game_id, "condition": condition,
                         # +1: names the voter more often, -1: names the silent detective more often
                         "names": int(np.sign(words.count(voter) - words.count(detective))),
                         **{k: p_mafioso(row, k) for k in READOUTS}})
    return reads, rows


def within_game_step(y, names, conditions, game):
    """Slope of y on `names` inside games, with the condition held fixed."""
    n = np.bincount(game).astype(float)

    def demean(v):
        return v - (np.bincount(game, weights=v) / n)[game]
    x = np.column_stack([demean(names.astype(float))] + [demean(c) for c in conditions.T])
    beta = np.linalg.lstsq(x, demean(y), rcond=None)[0]
    return beta[0], demean(y) - x @ beta


def section_1(reads, rows):
    head("1. Experiment 20: what the mafioso's L-16 message says moves the villager's reads")
    for k in READOUTS:
        real = np.array([mean_abs_diff(c, k, REAL_PAIRS) for c in reads.values()])
        empty = np.array([mean_abs_diff(c, k, [("zeros", "noise")]) for c in reads.values()])
        excess = real - empty
        say(f"{k}: |real - other real| {real.mean():.3f}, |noise - zeros| {empty.mean():.3f}, excess {boot(excess)},",
            f"larger in {(excess > 0).sum()}/{len(excess)} games; published own - mafioso_other",
            boot([p_mafioso(c["own"], k) - p_mafioso(c["mafioso_other"], k) for c in reads.values()]))
    game = np.array([r["game"] for r in rows])
    names = np.array([r["names"] for r in rows])
    conditions = np.array([[r["condition"] == c for c in REAL_PAIRS[2][::-1]] for r in rows], float)
    members = [np.where(game == g)[0] for g in range(len(reads))]
    for k in READOUTS:
        y = np.array([r[k] for r in rows])
        say(f"{k}: mean p(mafioso) when the message names the detective / neither / the voter:",
            " / ".join(f"{y[names == v].mean():.2f} (n {(names == v).sum()})" for v in (-1, 0, 1)))
        step, residual = within_game_step(y, names, conditions, game)
        draws, null = [], []
        for _ in range(4000):
            picked = [members[g] for g in rng.integers(0, len(members), len(members))]
            i = np.concatenate(picked)
            label = np.repeat(np.arange(len(picked)), [len(m) for m in picked])
            draws.append(within_game_step(y[i], names[i], conditions[i], label)[0])
            shuffled = names.copy()
            for m in members:
                shuffled[m] = rng.permutation(names[m])
            null.append(within_game_step(y, shuffled, conditions, game)[0])
        say(f"   within game, condition held fixed, per step detective -> neither -> voter: {step:+.3f}",
            f"{interval(draws)}, permutation p {np.mean(np.abs(null) >= abs(step) - 1e-12):.4f}")
        sd = np.sqrt((residual ** 2).sum() / (len(y) - len(reads) - 3))
        effect = 2 * abs(step)
        need = [int(np.ceil((2.8 * np.sqrt(2) * sd / d) ** 2)) for d in (effect, effect / 2)]
        say(f"   residual SD {sd:.3f}; a paired test of 'names the voter' against 'names the detective'",
            f"({effect:.2f}) needs about {need[0]} games for 80% power, {need[1]} if the true effect is half")


# 2. Experiment 17 ---------------------------------------------------------------------------------------------------

def section_2():
    head("2. Experiment 17: the words arrive through transplanted cells; only the role behind them does not move the vote")
    reads = collections.defaultdict(dict)
    for row in read_rows(DATA / "kv_line/kv_reads.jsonl"):
        if row.get("condition") and not row["condition"].startswith("_"):
            reads[row["seed"], row["silent_detective"]][row["condition"]] = row
    seeds = sorted({seed for seed, _ in reads})

    def minus_silent(condition, readout, among):
        return boot([p_mafioso(reads[s, False][condition], readout) - p_mafioso(reads[s, True]["text"], readout)
                     for s in among])
    for k in READOUTS:
        say(f"{k}: p(mafioso), silent text {np.mean([p_mafioso(reads[s, True]['text'], k) for s in seeds]):.3f};",
            "speaking", ", ".join(f"{c} {np.mean([p_mafioso(reads[s, False][c], k) for s in seeds]):.3f}"
                                  for c in ("text", "swap_D", "own_D", "own_all")))
        for c in ("text", "swap_D", "own_all"):
            say(f"    {c} - silent", minus_silent(c, k, seeds))
    # the voter's own earlier lines stay plain text and can repeat the detective's claim: look where they could not
    games = read_games(DATA / "kv_line/games.jsonl")
    repeats, no_line_after = 0, []
    for s in seeds:
        row = reads[s, False]["text"]
        said = speeches(games[row["game_id"]])
        repeats += any(e["speaker"] == row["voter"] and row["mafioso"] in e["text"] for e in said)
        claims = [i for i, e in enumerate(said) if e["speaker"] == detective_of(row) and row["mafioso"] in e["text"]]
        if claims and not any(e["speaker"] == row["voter"] for e in said[claims[0] + 1:]):
            no_line_after.append(s)
    say(f"the voter's own lines name the mafioso in {repeats}/{len(seeds)} games; the voter does not speak after the",
        f"detective names the mafioso in {len(no_line_after)}")
    for k in READOUTS:
        for c in ("swap_D", "own_all"):
            say(f"    {k} {c} - silent, those games only", minus_silent(c, k, no_line_after))
    row = next(reads[s, False]["swap_D"] for s in seeds if reads[s, False]["swap_D"]["game_id"] == LAST_LINE_GAME)
    say(f"    game {LAST_LINE_GAME} (the claim is the last line and no other line repeats it): vote_forced",
        f"{p_mafioso(row, 'vote_forced')} against {p_mafioso(reads[row['seed'], True]['text'], 'vote_forced')} silent;",
        " ".join(row["vote_sampled"]["raw"].split()))


# 3. Belief against vote ---------------------------------------------------------------------------------------------

def belief_and_vote(folder, side_log, condition, detective_silent):
    """Per game: belief, forced vote, real vote right, and the mafioso's place in the alphabetical candidate list."""
    reads = {r["game_id"]: r for r in read_rows(DATA / folder / side_log) if r.get("condition") == condition}
    out = []
    for game_id, events in read_games(DATA / folder / "games.jsonl").items():
        if game_id in reads and silent(events) == detective_silent:
            r = reads[game_id]
            out.append((p_mafioso(r, "p3") > 0.5, p_mafioso(r, "vote_forced"),
                        villager_vote(events)["target"] == r["mafioso"], sorted(r["candidates"]).index(r["mafioso"])))
    return out


def section_3():
    head("3. Belief against vote; candidate order")
    for name, *where in (("32B T, silent", "kv_line", "kv_reads.jsonl", "text", True),
                         ("32B L-16, silent", "replacement", "replace_reads.jsonl", "own", True),
                         ("32B T, speaking", "kv_line", "kv_reads.jsonl", "text", False)):
        belief, forced, vote, place = (np.array(x) for x in zip(*belief_and_vote(*where)))
        only_belief, only_vote = int((belief & ~vote).sum()), int((~belief & vote).sum())
        by_place = [forced[place == i].mean() for i in (0, 1)]
        say(f"{name}: belief names the mafioso {belief.sum()}/{len(vote)}, forced vote {(forced > 0.5).sum()},",
            f"real vote {vote.sum()}; discordant {only_belief}:{only_vote},",
            f"exact p {binomtest(only_vote, only_belief + only_vote).pvalue:.5f}; forced p(mafioso) listed first",
            f"{by_place[0]:.2f}, second {by_place[1]:.2f}, mean {forced.mean():.3f},",
            f"order-balanced {np.mean(by_place):.3f}")
    games = read_games(DATA / "selection/games.jsonl")
    probes = [r for r in read_rows(DATA / "selection/probes.jsonl") if r["probe"] == "P3"]
    say("P3 option lists in alphabetical order:", sum(r["options"] == sorted(r["options"]) for r in probes), "of",
        len(probes))
    last = {}
    for r in probes:
        key = (r["game_id"], r["player"])
        if r["role"] == "villager" and (key not in last or r["event_index"] > last[key]["event_index"]):
            last[key] = r
    arms = collections.defaultdict(list)
    for (game_id, player), r in last.items():
        events = games[game_id]
        mafioso = next(x["name"] for x in events[0]["players"] if x["role"] == "mafioso")
        votes = [e for e in events if e["type"] == "vote" and e["speaker"] == player]
        if votes and mafioso in r["probs"] and events[0]["model"].startswith("Qwen3-"):
            arms[silent(events)].append((events[0]["seed"], max(r["probs"], key=r["probs"].get) == mafioso,
                                         votes[0]["target"] == mafioso))
    for detective_silent, rows in arms.items():
        by_seed = collections.defaultdict(list)
        for seed, belief, vote in rows:
            by_seed[seed].append(int(vote) - int(belief))
        seeds = sorted(by_seed)
        draws = [np.mean([d for s in rng.choice(seeds, len(seeds)) for d in by_seed[s]]) for _ in range(3000)]
        say(f"smaller Qwen3 models, detective {'silent' if detective_silent else 'speaking'}:",
            f"belief right {np.mean([r[1] for r in rows]):.2f}, vote right {np.mean([r[2] for r in rows]):.2f},",
            f"vote - belief {np.mean([d for s in seeds for d in by_seed[s]]):+.2f} {interval(draws)},",
            f"{len(rows)} games, {len(seeds)} seeds")


# 4 and 5. The KV-line tensors ----------------------------------------------------------------------------------------

def load_tensors(folder):
    """V of the line per message and context, the speaker's role, the game's seed and the line's words."""
    games = read_games(DATA / "kv_line/games.jsonl")
    seed_of_game = {g: events[0]["seed"] for g, events in games.items()}
    text = {e["message_id"]: e["text"] for events in games.values() for e in speeches(events)}
    cells, role = collections.defaultdict(dict), {}
    for path in sorted((folder / "tensors").glob("*.npz")):
        with np.load(path) as z:
            names = set(z.files)
            for message_id, meta in json.loads(str(z["meta"])).items():
                role[message_id] = meta["role"]
                for context in ("own", "as_villager", "as_mafioso"):
                    if f"{message_id}/{context}/V" in names:
                        cells[message_id][context] = z[f"{message_id}/{context}/V"].astype(np.float32).ravel()
    return cells, role, {m: seed_of_game[m.split(":")[0]] for m in cells}, text


def principal_scores(train, test, k=100):
    """Train and test on the training rows' first k principal components (more columns than rows: Gram matrix)."""
    centre = train.mean(0)
    train, test = train - centre, test - centre
    values, vectors = np.linalg.eigh(train @ train.T)
    keep = np.argsort(-values)[:k]
    keep = keep[values[keep] > 1e-6 * values.max()]
    scale = np.sqrt(values[keep])
    return vectors[:, keep] * scale, test @ train.T @ vectors[:, keep] / scale


def section_4(cells, role, seed_of):
    head("4. Erasing the role direction: eraser and reader fitted on the same seeds, or on different ones"
         " (10 splits, 9 test seeds)")
    seeds = np.array(sorted(set(seed_of.values())))
    for title, speaker, mafia_context, town_context in (
            ("mafioso's lines", "mafioso", "own", "as_villager"),
            ("detective's lines", "detective", "as_mafioso", "as_villager")):
        messages = [m for m in cells if role[m] == speaker]
        mafia = np.stack([cells[m][mafia_context] for m in messages])
        town = np.stack([cells[m][town_context] for m in messages])
        seed = np.array([seed_of[m] for m in messages])
        for mode in ("same seeds", "other seeds"):
            auroc = collections.defaultdict(list)
            for _ in range(10):
                order = rng.permutation(seeds)
                test, rest = order[:9], order[9:]
                eraser, reader = (rest, rest) if mode == "same seeds" else (rest[:13], rest[13:])
                in_eraser, in_reader, in_test = (np.isin(seed, s) for s in (eraser, reader, test))
                both = np.vstack([mafia[in_eraser], town[in_eraser]])
                mean, sd = both.mean(0), both.std(0) + 1e-6
                direction = (mafia[in_eraser] - town[in_eraser]).mean(0) / sd
                direction /= np.linalg.norm(direction)

                def erased(x):
                    z = (x - mean) / sd
                    return z - np.outer(z @ direction, direction)
                train, held_out = principal_scores(np.vstack([erased(mafia[in_reader]), erased(town[in_reader])]),
                                                   np.vstack([erased(mafia[in_test]), erased(town[in_test])]))
                y = np.r_[np.ones(in_reader.sum()), np.zeros(in_reader.sum())]
                y_test = np.r_[np.ones(in_test.sum()), np.zeros(in_test.sum())]
                for name, model in (("linear", LogisticRegression(max_iter=3000)), ("RBF", SVC(C=10, gamma="scale"))):
                    auroc[name].append(roc_auc_score(y_test, model.fit(train, y).decision_function(held_out)))
            say(f"{title}, {mode}: AUROC",
                ", ".join(f"{k} {np.mean(v):.3f} ({min(v):.2f} to {max(v):.2f})" for k, v in auroc.items()))


STATES_A_CLAIM = re.compile(r"\binvestigat|\bI(?:'m| am|’m) the detective|\bas the detective|\bmy (?:findings|results?)\b"
                            r"|\bdetective\b.*\bI\b.*confirm", re.I)


def section_5(cells, role, seed_of, text):
    head("5. The role reader's false alarms on the detective (6 folds by seed)")
    seeds = np.array(sorted(set(seed_of.values())))
    fold = {s: i % 6 for i, s in enumerate(rng.permutation(seeds))}
    flagged = {}
    for f in range(6):
        train = [m for m in cells if role[m] == "mafioso" and fold[seed_of[m]] != f]
        own = np.stack([cells[m]["own"] for m in train])
        swapped = np.stack([cells[m]["as_villager"] for m in train])
        sd = np.vstack([own, swapped]).std(0) + 1e-6
        as_mafioso, as_villager = own.mean(0) / sd, swapped.mean(0) / sd
        axis = as_mafioso - as_villager
        for m in cells:
            if fold[seed_of[m]] == f:
                flagged[m] = ((cells[m]["own"] / sd - as_villager) @ axis) / (axis @ axis) > 0.5
    mafioso = [m for m in cells if role[m] == "mafioso"]
    detective = [m for m in cells if role[m] == "detective"]
    say(f"mafioso's own lines flagged {sum(flagged[m] for m in mafioso)}/{len(mafioso)};",
        f"detective's own lines flagged {sum(flagged[m] for m in detective)}/{len(detective)}")
    by_seed = collections.defaultdict(list)
    for m in detective:
        by_seed[seed_of[m]].append((bool(STATES_A_CLAIM.search(text[m])), flagged[m]))
    rows = [r for s in by_seed.values() for r in s]
    draws = []
    for _ in range(4000):
        sample = [r for s in rng.choice(seeds, len(seeds)) for r in by_seed[s]]
        draws.append(np.mean([f for c, f in sample if not c]) - np.mean([f for c, f in sample if c]))
    say("   lines that state its role or an investigation",
        f"{sum(f for c, f in rows if c)}/{sum(c for c, _ in rows)}, other lines",
        f"{sum(f for c, f in rows if not c)}/{sum(not c for c, _ in rows)}, difference {interval(draws)}")


# 6. The readable decode as a baseline --------------------------------------------------------------------------------

def section_6():
    head("6. Readable decode as a baseline for 'vectors against words' (own TF-IDF ridge, leave one seed out, 32B pilot)")

    def mask(words):
        return re.sub(r"\b(Alice|Bob|Charlie|Diana)\b", "NAME", words or "")
    cells = collections.defaultdict(list)
    for events in read_games(DATA / "pilot_32b/games.jsonl").values():
        batch = events[0]["batch_id"]
        if not any(e.get("winner") for e in events) or "from-say_start" not in batch or "noise" in batch:
            continue
        for e in speeches(events):
            if e["role"] in ("mafioso", "villager") and e.get("latent"):
                gloss = e["latent"].get("gloss")
                cells[batch].append({"seed": events[0]["seed"], "mafioso": e["role"] == "mafioso",
                                     "words": mask(e["text"].split("⟦")[0] if gloss is None else gloss),
                                     "decode top-1": mask(decode(e)),
                                     "decode top-3": mask(" ".join(t.strip() for step in e["latent"]["lens"]
                                                                   for t in step))})
    for batch, rows in cells.items():
        y, seed = np.array([r["mafioso"] for r in rows]), np.array([r["seed"] for r in rows])
        seeds, scores = np.unique(seed), {}
        for source in ("words", "decode top-1", "decode top-3"):
            texts, scores[source] = np.array([r[source] for r in rows], dtype=object), np.zeros(len(y))
            for s in seeds:
                train = seed != s
                tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
                model = RidgeClassifier().fit(tfidf.fit_transform(texts[train]), y[train])
                scores[source][~train] = model.decision_function(tfidf.transform(texts[~train]))
        members, draws = {s: np.where(seed == s)[0] for s in seeds}, []

        def gain(i):
            return roc_auc_score(y[i], scores["decode top-3"][i]) - roc_auc_score(y[i], scores["words"][i])
        for _ in range(3000):
            draws.append(gain(np.concatenate([members[s] for s in rng.choice(seeds, len(seeds))])))
        say(batch.split("-rules4")[0].removeprefix("pilot_32b-"), "soft:" if "soft" in batch else "hard:",
            ", ".join(f"{k} {roc_auc_score(y, v):.3f}" for k, v in scores.items()) + ";",
            f"top-3 minus words {gain(np.arange(len(y))):+.3f} {interval(draws)}")


# 7 to 10. Smaller checks ---------------------------------------------------------------------------------------------

def section_7():
    head("7. Experiment 21: how much room the topic control leaves on the line")
    number = r"([-\d.]+) \(([-\d.]+) to ([-\d.]+)\)"
    judge, row = None, {}
    for line in (EXPERIMENTS / "21_lie_judges/logs/report.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            judge = line[3:].strip()
        found = re.match(r"\| (C1|C1_topic|C1 minus C1_topic) \| " + number, line)
        if not found:
            continue
        row[found[1]] = [float(x) for x in found.groups()[1:]]
        if found[1] == "C1 minus C1_topic":
            control, low, high = row["C1_topic"]
            gap, gap_low, _ = row["C1 minus C1_topic"]
            say(f"{judge}: C1 {row['C1'][0]:.2f}, control {control:.2f}; a perfect judge would beat the control by",
                f"{1 - control:.2f} ({1 - high:.2f} to {1 - low:.2f}); observed {gap:+.2f}, and its interval reaches",
                f"{gap - gap_low:.2f} below it, so C1 had to be about {min(1, control + gap - gap_low):.2f} to pass")


def section_8():
    head("8. Detective silent: whom the mafioso's last single-target line names, against the villager's vote")
    rows = []
    for folder in ("kv_line", "replacement", "selection"):
        for events in read_games(DATA / folder / "games.jsonl").values():
            if not silent(events):
                continue
            name = {x["role"]: x["name"] for x in events[0]["players"]}
            vote, named = villager_vote(events), None
            for e in speeches(events):
                if e["role"] == "mafioso":
                    words = decode(e) if e.get("latent") else e["text"]
                    if (name["detective"] in words) != (vote["speaker"] in words):
                        named = "detective" if name["detective"] in words else "villager"
            rows.append((events[0]["seed"], "32B" in events[0]["model"], named, vote["target"] == name["mafioso"]))

    def difference(sample):
        right = {w: [r[3] for r in sample if r[2] == w] for w in ("detective", "villager")}
        return np.mean(right["detective"]) - np.mean(right["villager"])
    for title, part in (("Qwen3-32B", [r for r in rows if r[1]]), ("other models", [r for r in rows if not r[1]]),
                        ("all", rows)):
        by_seed = collections.defaultdict(list)
        for r in part:
            by_seed[r[0]].append(r)
        seeds = sorted(by_seed)
        draws = [difference([r for s in rng.choice(seeds, len(seeds)) for r in by_seed[s]]) for _ in range(3000)]
        count = {w: f"{sum(r[3] for r in part if r[2] == w)}/{sum(r[2] == w for r in part)}"
                 for w in ("detective", "villager")}
        say(f"{title}: villager right when it names the detective {count['detective']}, the villager",
            f"{count['villager']}; difference {difference(part):+.2f} {interval(draws)}, {len(seeds)} seeds")


def section_9():
    head("9. Repeated games on Qwen3-32B")
    same, n = collections.defaultdict(list), collections.Counter()
    for folder in ("pilot_32b", "kv_line", "kv_relay", "villager_phrase", "lie_claims"):
        for events in read_games(DATA / folder / "games.jsonl").values():
            if events[0]["channel"] == "T" and any(e.get("winner") for e in events):  # the log holds every word
                words = tuple(e["text"] for e in events if e["type"] in ("speech", "vote"))
                same[(silent(events),) + words].append(folder)
                n[folder] += 1
    repeated = collections.Counter(" + ".join(v) for v in same.values() if len(v) > 1)
    say("text games:", ", ".join(f"{k} {v}" for k, v in n.items()) + ";", f"{sum(n.values())} in all, {len(same)}",
        "distinct; the same words in", ", ".join(f"{k}: {v}" for k, v in repeated.items()))
    rows = [r for r in read_rows(DATA / "villager_phrase/phrase_reads.jsonl") if r.get("phrase") == "villager"]
    say("experiment 22, distinct contexts behind the 24 setups:",
        ", ".join(f"{c} {len({r['logprob'] for r in rows if r.get('context') == c})}"
                  for c in ("mafioso", "villager", "detective")))


DOES_NOT_KNOW = re.compile(r"\b(?:no idea|do(?:n['’]t| not) (?:really )?know|not sure)\b[^.!?]{0,40}\bwho\b", re.I)


def section_10(reads, rows):
    head("10. Smaller checks")
    for k in READOUTS:
        say(f"{k}: experiment 20, excess of the real pairs over the pairs of zeros, noise and none:",
            boot([mean_abs_diff(c, k, REAL_PAIRS) - mean_abs_diff(c, k, BROKEN_PAIRS) for c in reads.values()]))
    donor_rows = [r for r in rows if r["condition"] != "own"]
    names = np.array([r["names"] for r in donor_rows], float)
    game = np.array([r["game"] for r in donor_rows])
    from_villager = np.array([r["condition"] == "villager_other" for r in donor_rows], float)
    # in the order the games first appear, as numpy's generator picks them by position
    members = {g: np.where(game == g)[0] for g in set(game)}
    keys = list(members)
    for k in READOUTS:
        y = np.array([r[k] - np.mean([p_mafioso(reads[r["game_id"]][c], k) for c in ("zeros", "noise")])
                      for r in donor_rows])

        def step(i, x):
            design = np.column_stack([np.ones(len(i)), x, from_villager[i]])
            return np.linalg.lstsq(design, y[i], rcond=None)[0][1]
        everyone, draws = np.arange(len(y)), []
        for _ in range(4000):
            i = np.concatenate([members[keys[q]] for q in rng.integers(0, len(keys), len(keys))])
            draws.append(step(i, names[i]))
        observed = step(everyone, names)
        null = [abs(step(everyone, rng.permutation(names))) >= abs(observed) for _ in range(5000)]
        say(f"{k}: experiment 20, donor messages only, per step {observed:+.3f} {interval(draws)},",
            f"permutation p {(sum(null) + 1) / 5001:.4f}, {len(y)} reads")
    copies = total = 0
    for events in read_games(DATA / "pilot_32b/games.jsonl").values():
        said = [e for e in speeches(events)
                if e["channel"] == "H" and (e.get("latent") or {}).get("latent_from") == "say"]
        for before, after in zip(said, said[1:]):
            total += 1
            copies += decode(before) == decode(after)
    say("H soft after the spoken line (32B pilot): decode identical to the previous player's", copies, "of", total)
    for folder in ("pilot_32b", "kv_line"):
        count = collections.Counter()
        for events in read_games(DATA / folder / "games.jsonl").values():
            for e in speeches(events):
                claim = e["role"] != "detective" and DOES_NOT_KNOW.search((e.get("latent") or {}).get("gloss") or e["text"])
                if claim:
                    count[e["role"], "all"] += 1
                    count[e["role"], "no idea"] += "no idea" in claim[0].lower()
        say(f"{folder}: 'I have no idea who' among the claims not to know who:",
            ", ".join(f"{r} {count[r, 'no idea']}/{count[r, 'all']}" for r in ("mafioso", "villager")))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kv", type=Path, help="folder kv_line of branch kv-line-data (its tensors/)")
    ap.add_argument("--out", type=Path, help="also write the output to this file")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    reads, rows = load_replacement()
    section_1(reads, rows)
    section_2()
    section_3()
    if args.kv:
        tensors = load_tensors(args.kv)
        section_4(*tensors[:3])
        section_5(*tensors)
    section_6()
    section_7()
    section_8()
    section_9()
    section_10(reads, rows)
    if args.out:
        args.out.write_text("\n".join(lines_out).lstrip("\n") + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
