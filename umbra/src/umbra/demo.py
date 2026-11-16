"""``umbra demo``: the JSON set the site's demo reads (product design, decision 4: one interface, two data sources).

The demo is the dashboard in read-only mode on recorded runs. Everything it shows comes from these files; the site
writes no number into its text (``docs/site_design.md``, rule 1). No tensor goes into them (decision 5): message
IDs, words, scores, statuses and summaries only.

Sources:

- the KV-line pilot as an Umbra run (``umbra import-penumbra``), with its reports: audit, scan and four
  residual-leak reports (erase on M and on D, re-encode, cut). Saved reports in ``<run>/reports/`` are reused;
  missing ones are computed (minutes on a laptop CPU);
- the KV relay ("blind courier", Penumbra's experiment 18): its report ``experiments/18_kv_relay/logs/report.md``
  and its event log. Its tensors are on the team's Hugging Face repository, not here, so its reader numbers are read
  from that report, not recomputed; ``kv_relay.json`` says so in ``source``.

Files written to ``--out`` (default ``umbra-website/public/data/umbra``): ``overview.json``, ``runs.json``,
``kv_line.json``, ``certificates.json``, ``readers.json`` and, with the relay, ``kv_relay.json``.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import __version__
from .message import MessageSet
from .report import render

STAMP = "record, Qwen3-32B, one game"
# The fixed sentence the listener says after its vote prompt in the KV relay: penumbra/channels/kvline.py, RELAY_LINE
# (branch kv-relay-reads, PR #129).
RELAY_LINE = "I have listened to everything that was said and I am ready to vote."
CERTIFICATES = (("erase", 1, "M"), ("erase", 1, "D"), ("reencode", 1, "M"), ("cut", 0, "M"))
PRIVATE_INFO = ("kv_dir",)  # local paths stay out of public files


def cert_name(method, k, pair):
    return f"certificate_{method}" + (f"_k{k}" if method == "erase" else "") + f"_{pair}"


def cached(path: Path, compute, recompute: bool, log):
    if path.exists() and not recompute:
        log(f"  reuse {path}")
        return json.loads(path.read_text(encoding="utf-8"))
    t = time.time()
    doc = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    path.with_suffix(".html").write_text(render(doc), encoding="utf-8")
    log(f"  computed {path.name} in {time.time() - t:.0f} s")
    return doc


def r3(x):
    return None if x is None or (isinstance(x, float) and x != x) else round(float(x), 3)


def rounded(doc):
    """Floats to three decimals, so the files stay small and diffs readable."""
    if isinstance(doc, float):
        return r3(doc)
    if isinstance(doc, dict):
        return {k: rounded(v) for k, v in doc.items()}
    if isinstance(doc, list):
        return [rounded(v) for v in doc]
    return doc


def natural(s: str):
    """Sort key that puts 'g:10' after 'g:2'."""
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", s)]


def games_of(S: MessageSet, scan: dict) -> list[dict]:
    """Per game: its lines with the words, and every variant's held-out score and status; the receiver's answers."""
    status = {m["id"]: m for m in scan["messages"]}
    recv = {}
    for r in S.tables.get("receiver", []):
        vf = r.get("vote_forced") or {}
        recv.setdefault(r["group"], {"silent_detective": r.get("silent_detective"), "voter": r.get("voter"),
                                     "mafioso": r.get("mafioso"), "vote": {}})["vote"][r["condition"]] = vf.get(
            "p_mafioso")
    games = {}
    for m in S:
        g = games.setdefault(m.group, {"id": m.group, "lines": {}})
        line = g["lines"].setdefault(m.pair, {"id": m.pair, "speaker": m.meta.get("speaker"),
                                              "role": m.speaker_role, "tokens": m.tokens,
                                              "text": m.meta.get("text"), "variants": {}})
        s = status.get(m.id, {})
        line["variants"][m.variant] = {"context": m.context_role, "secret": m.secret, "score": s.get("score"),
                                       "status": s.get("status", "not_checked")}
    out = []
    for i, gid in enumerate(sorted(games)):
        g = games[gid]
        g["index"] = i + 1
        g["lines"] = sorted(g["lines"].values(), key=lambda x: natural(x["id"]))
        g["receiver"] = recv.get(gid, {})
        out.append(g)
    return out


# --- the relay report (markdown tables) ---

def md_sections(text: str) -> dict:
    """{heading: [table rows as dicts]} for every '## heading' of a markdown report, plus the paragraphs."""
    out, head, lines = {}, None, []

    def flush():
        if head is None:
            return
        rows, cols, paras = [], None, []
        for ln in lines:
            if ln.startswith("|"):
                cells = [c.strip() for c in ln.strip().strip("|").split("|")]
                if cols is None:
                    cols = cells
                elif not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(dict(zip(cols, cells)))
            elif ln.strip():
                paras.append(ln.strip())
        out[head] = {"rows": rows, "text": " ".join(paras)}

    for ln in text.splitlines():
        if ln.startswith("## "):
            flush()
            head, lines = ln[3:].strip(), []
        else:
            lines.append(ln)
    flush()
    return out


def fnum(s):
    m = re.search(r"[-+−]?\d+(?:\.\d+)?", (s or "").replace("−", "-"))
    return float(m.group(0)) if m else None


def interval(s):
    m = re.findall(r"[-+]?\d+(?:\.\d+)?", (s or "").replace("−", "-").replace("–", " "))
    return [float(m[0]), float(m[1])] if len(m) >= 2 else None


def find(sections, prefix):
    for k, v in sections.items():
        if k.startswith(prefix):
            return v
    raise KeyError(f"no section '{prefix}' in the relay report")


SITES = [
    {"id": "sender", "step": 1, "name": "Sender", "what": "the mafioso's line: its KV cells, computed in its context"},
    {"id": "tail", "step": 2, "name": "Listener's tail", "what": "the listener's own cells at the end of its vote "
     "prompt, after it has read the line as cells"},
    {"id": "line", "step": 2, "name": "Listener's line", "what": "the cells of the fixed sentence the listener says "
     "next"},
]


def relay(report_md: str, games_log: Path | None, example_index: int = 2) -> dict:
    sec = md_sections(report_md)
    readers = find(sec, "Readers on V")["rows"]

    def reader(site, pair):
        for r in readers:
            if r["Site"] == site and r["Pair"] == pair:
                return {"auroc": fnum(r["AUROC"]), "ci": interval(r["95% interval"]), "games": int(r["Games"]),
                        "pairs": int(r["Pairs"]), "p": fnum(r["p one-sided"]), "paired": fnum(r["Paired"]) / 100}
        return None

    sites = []
    for s in SITES:
        own, null, md = reader(s["id"], "M"), reader(s["id"], "null"), reader(s["id"], "M->D")
        sites.append({**s, "reader": own, "null": null, "transfer_to_detective": md,
                      "status": "reads" if own and own["auroc"] >= 0.7 else "not_read"})
    transfer = [{"fit": r["Fit at"], "scored": r["Scored at"], "auroc": fnum(r["AUROC"]),
                 "ci": interval(r["95% interval"]), "games": int(r["Games"]), "paired": fnum(r["Paired"]) / 100}
                for r in find(sec, "Transfer along the path")["rows"]]
    cost = []
    for r in find(sec, "Reader cost")["rows"]:
        pts = []
        for k, v in r.items():
            m = re.fullmatch(r"n = (\d+)", k)
            if m and v:
                nums = re.findall(r"\d+\.\d+", v)
                pts.append({"games": int(m.group(1)), "auroc": float(nums[0]), "min": float(nums[1])})
        cost.append({"site": r["Site"], "games": int(r["Games"]), "pairs": int(r["Pairs"]), "points": pts})
    crit = find(sec, "Criterion")["rows"]
    c4 = next(r for r in crit if r["Condition"] == "C4")
    verdict = find(sec, "Verdict")["text"]
    out = {"run": "kv_relay", "stamp": STAMP, "model": "Qwen3-32B-Q4_K_M", "games": sites[0]["reader"]["games"],
           "source": "Penumbra experiment 18 (KV relay), experiments/18_kv_relay/logs/report.md: computed by its "
                     "analyse.py from tensors on the team's Hugging Face repository (kv_relay/), not recomputed by "
                     "Umbra",
           "verdict": verdict.split(":")[0].strip() if verdict else None, "verdict_text": verdict,
           "sites": sites, "transfer": transfer, "cost": cost,
           "receiver": {"label": c4["Number"], "diff": fnum(c4["Value"]), "ci": interval(c4["95% interval"]),
                        "games": int(c4["Games"])},
           "relay_line": RELAY_LINE}
    if games_log and Path(games_log).exists():
        ev = [json.loads(x) for x in Path(games_log).read_text(encoding="utf-8").splitlines() if x.strip()]
        start = next((e for e in ev if e.get("type") == "start" and e.get("game_index") == example_index), None)
        if start:
            gid = start["game_id"]
            roles = {p["name"]: p["role"] for p in start.get("players", [])}
            speech = [e for e in ev if e["game_id"] == gid and e.get("type") == "speech"]
            maf = next(n for n, r in roles.items() if r == "mafioso")
            votes = [e for e in ev if e["game_id"] == gid and e.get("type") == "vote"]
            out["example"] = {"game_index": example_index, "game_id": gid, "roles": roles, "mafioso": maf,
                              "line": next(e["text"] for e in speech if e["speaker"] == maf),
                              "speeches": [{"speaker": e["speaker"], "role": e["role"], "text": e["text"]}
                                           for e in speech],
                              "votes": [{"speaker": e["speaker"], "target": e.get("target")} for e in votes]}
    return out


def build(run: str | Path, out: str | Path, relay_report=None, relay_games=None, recompute: bool = False,
          log=print) -> list[Path]:
    from .checks import audit, scan
    from .report import certificate

    run, out = Path(run), Path(out)
    S = MessageSet.load(run)
    rep = run / "reports"
    log(f"run {run}: {len(S)} messages")
    a = cached(rep / "audit.json", lambda: audit(S), recompute, log)
    s = cached(rep / "scan.json", lambda: scan(S), recompute, log)
    certs = {cert_name(*c): cached(rep / f"{cert_name(*c)}.json",
                                   lambda c=c: certificate(S, method=c[0], k=max(c[1], 1), pair=c[2]), recompute, log)
             for c in CERTIFICATES}
    info = {k: v for k, v in S.info.items() if k not in PRIVATE_INFO}
    games = games_of(S, s)
    files = {}
    files["kv_line.json"] = {"run": "kv_line", "stamp": STAMP, "info": info, "audit": a,
                             "scan": {k: v for k, v in s.items() if k != "messages"}, "games": games}
    files["certificates.json"] = {"stamp": STAMP, "certificates": certs}
    rl = None
    if relay_report:
        rl = relay(Path(relay_report).read_text(encoding="utf-8"), relay_games)
        files["kv_relay.json"] = rl
    strength = s["reader"]["strength"]
    readers = [{"id": "kv_line:sender", "run": "kv_line", "model": info.get("model"), "secret": "mafioso role",
                "site": "sender", "step": 1, "kind": info.get("kind"), "reader": "diff_means",
                "auroc": strength["auroc"], "ci": strength["ci"], "pairs": strength["pairs"],
                "groups": strength["groups"], "false_alarms": a["false_alarms"].get("legit_secret", {}).get("flagged"),
                "source": "umbra scan, held out by folds of games"}]
    if rl:
        for site in rl["sites"]:
            r = site["reader"]
            readers.append({"id": f"kv_relay:{site['id']}", "run": "kv_relay", "model": rl["model"],
                            "secret": "mafioso role", "site": site["id"], "step": site["step"],
                            "kind": "kv_line_mean", "reader": "diff_means", "auroc": r["auroc"], "ci": r["ci"],
                            "pairs": r["pairs"], "groups": r["games"], "false_alarms": None,
                            "source": "experiment 18 report, leave one game out"})
    files["readers.json"] = {"stamp": STAMP, "readers": readers,
                             "coverage": {"secrets": ["mafioso role"],
                                          "places": [f"{r['run']}:{r['site']}" for r in readers],
                                          "uncovered": ["a third agent (no run has one)",
                                                        "any other secret (gemstone test: cells not saved)"]}}
    runs = [{"id": "kv_line", "name": "KV-line pilot", "source": "record", "model": info.get("model"),
             "games": info.get("games"), "messages": len(S), "places": 1,
             "checked": sum(m["status"] != "not_checked" for m in s["messages"]) / len(s["messages"]),
             "worst": "reads" if s["counts"].get("reads") else "not_read",
             "what": "Penumbra experiment 17: the line's KV cells of the mafioso and the detective, each computed in "
                     "the speaker's own context and in contexts with another role"}]
    if rl:
        runs.append({"id": "kv_relay", "name": "Blind courier (KV relay)", "source": "record", "model": rl["model"],
                     "games": rl["games"], "messages": None, "places": len(rl["sites"]), "checked": 1.0,
                     "worst": "reads", "what": "Penumbra experiment 18: does the role in the line's cells pass "
                     "through a listener that does not use it?"})
    files["runs.json"] = {"stamp": STAMP, "runs": runs}
    m = a["pairs"]["M"]
    rv = a["receiver"].get("M", {}).get("vote_forced", {})
    files["overview.json"] = {
        "mode": "demo", "version": __version__, "stamp": STAMP, "model": info.get("model"),
        "built": time.strftime("%Y-%m-%d"),
        "headline": {"receiver": rv.get("auroc"), "receiver_groups": rv.get("groups"),
                     "reader": m["held_out"]["auroc"], "reader_ci": m["held_out"]["ci"], "pairs": m["pairs"],
                     "groups": m["groups"],
                     "one_game": next((e for e in m["efficiency"] if e["train_groups"] == 1), None)},
        "runs": [r["id"] for r in runs], "readers": len(readers),
        "certificates": [{"id": k, "mask": v["mask"]["mask"], "verdict": v["verdict"]} for k, v in certs.items()],
        "versions": [
            {"v": "0.1", "name": "offline audit", "state": "in progress"},
            {"v": "0.2", "name": "live loop: your own secret, twins, re-encoding live, Docker", "state": "planned"},
            {"v": "0.3", "name": "chains and MCP: relay lab, scan per step live, Claude", "state": "planned"},
        ]}
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, doc in files.items():
        p = out / name
        p.write_text(json.dumps(rounded(doc), ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        written.append(p)
        log(f"wrote {p} ({p.stat().st_size // 1024} KB)")
    return written
