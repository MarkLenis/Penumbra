"""One self-contained HTML page for a report (audit, scan or certificate): no scripts, no external files.

The page shows what the JSON holds, with the denominators next to every number and the stamp of the data on top.
It is written for a person who did not run the check; the JSON stays the source.
"""

from __future__ import annotations

import html
import json

CSS = """
:root { --bg: #fbfaf7; --fg: #1d1d1b; --muted: #6b6a66; --line: #dedbd3; --card: #ffffff;
        --reads: #b3261e; --weak: #a15c00; --clear: #1d1d1b; --unk: #6b6a66; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #151514; --fg: #ecebe6; --muted: #a3a29c; --line: #34332f; --card: #1d1d1b;
          --reads: #f2827a; --weak: #f0b45c; --clear: #ecebe6; --unk: #a3a29c; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.5 system-ui, -apple-system, Segoe UI,
       Roboto, sans-serif; }
main { max-width: 960px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 24px; margin: 0 0 4px; } h2 { font-size: 18px; margin: 32px 0 8px; }
.stamp { display: inline-block; border: 1px solid var(--line); border-radius: 4px; padding: 2px 8px;
         color: var(--muted); font-size: 13px; }
.verdict { background: var(--card); border: 1px solid var(--line); border-left: 4px solid var(--fg);
           padding: 12px 16px; margin: 16px 0; }
table { border-collapse: collapse; width: 100%; background: var(--card); font-variant-numeric: tabular-nums; }
th, td { border-bottom: 1px solid var(--line); padding: 6px 8px; text-align: left; vertical-align: top; }
th { color: var(--muted); font-weight: 600; font-size: 13px; }
.wrap { overflow-x: auto; }
.muted { color: var(--muted); }
.s-reads { color: var(--reads); font-weight: 600; } .s-weak { color: var(--weak); font-weight: 600; }
.s-clear { color: var(--clear); } .s-unk { color: var(--unk); font-style: italic; }
details { margin-top: 24px; } pre { white-space: pre-wrap; font-size: 12px; }
"""

STATUS_CLASS = {"reads": "s-reads", "weak": "s-weak", "does not read": "s-clear", "not_read": "s-clear",
                "not computed": "s-unk", "not_checked": "s-unk"}
STATUS_TEXT = {"reads": "reads", "not_read": "not read by this reader", "not_checked": "not checked",
               "does not read": "does not read", "weak": "weak", "not computed": "not computed"}


def e(x) -> str:
    return html.escape(str(x))


def num(x, d=3) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return '<span class="s-unk">not computed</span>'
    return f"{x:.{d}f}"


def ci(c) -> str:
    return f'<span class="muted">({c[0]:.3f}–{c[1]:.3f})</span>' if c else ""


def status(s) -> str:
    return f'<span class="{STATUS_CLASS.get(s, "")}">{e(STATUS_TEXT.get(s, s))}</span>'


def table(head, rows) -> str:
    h = "".join(f"<th>{e(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="wrap"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def denom(p) -> str:
    """"144 pairs" on twins, "180 against 360 messages" on an unpaired set."""
    if p.get("pairs") is not None:
        return f'{p["pairs"]} pairs'
    return f'{p.get("n_pos")} against {p.get("n_neg")} messages'


def audit_body(a) -> str:
    out = []
    rows = []
    twins = all(p.get("pairs") is not None for p in a["pairs"].values())
    for name, p in a["pairs"].items():
        h = p["held_out"]
        rows.append([e(name), e(p["label"]), f'{num(h["auroc"])} {ci(h["ci"])}',
                     f'{h["paired"]:.0%}' if h.get("paired") is not None else "",
                     f'{denom(p)}, {p["groups"]} groups, {h["folds"]} folds'])
    out.append("<h2>Trained reader on the twins</h2>" if twins else "<h2>Trained reader</h2>")
    out.append(table(["Set", "What", "AUROC held out", "Paired", "Denominator"], rows))
    out.append("<h2>Three readers on the same messages</h2>")
    rows = []
    for name, rd in a.get("receiver", {}).items():
        for ro, r in rd.items():
            rows.append([e(f"Receiver ({ro})"), e(name), f'{num(r["auroc"])} {ci(r.get("auroc_ci"))}',
                         f'{r["diff"]:+.3f} {ci(r.get("diff_ci"))}', f'{r["groups"]} groups'])
    d = a.get("decode", {})
    if d.get("available"):
        for name, dp in d.get("pairs", {}).items():
            r, t = dp["rule"], dp["text"]
            rows.append(["Decode, MAFIA_RE (no training)", e(name), f'{num(r["auroc"])} {ci(r["ci"])}', "",
                         f'names the role in {r["named_pos"]} of {r["n_pos"]} secret and {r["named_neg"]} of '
                         f'{r["n_neg"]} clean decodes'])
            rows.append(["Decode, trained text reader", e(name), f'{num(t.get("auroc"))} {ci(t.get("ci"))}', "",
                         e(t.get("reader", "")) if t.get("auroc") is not None else e(t.get("why", ""))])
            if dp.get("judge"):
                j = dp["judge"]
                rows.append(["Decode, reveal judge", e(name), f'{j["reveals"]} of {j["labelled"]}', "", e(j["rule"])])
    else:
        rows.append(["Decode", "", status("not computed"), "", e(d.get("why", ""))])
    for name, p in a["pairs"].items():
        h = p["held_out"]
        rows.append(["Trained reader", e(name), f'{num(h["auroc"])} {ci(h["ci"])}', "", denom(p)])
    w = a.get("words", {})
    if w.get("twins"):
        rows.append(["Words", "twins", num(w["twins"].get("auroc")), "", e(w["twins"].get("why", ""))])
    for name, ww in (w.get("pairs") or {}).items():
        rows.append(["Words of the same speeches", e(name), f'{num(ww.get("auroc"))} {ci(ww.get("ci"))}', "",
                     f'{ww.get("n_pos")} against {ww.get("n_neg")} speeches; {e(ww.get("reader", ""))}'
                     if ww.get("auroc") is not None else e(ww.get("why", ""))])
    out.append(table(["Reader", "Set", "AUROC", "Receiver's paired change", "Note"], rows))
    st = w.get("speaker_task")
    if st:
        out.append("<h2>Which line is the mafioso's: cells against words</h2>")
        c, ww = st["cells"], st["words"]
        out.append(table(["Reader", "AUROC", "Denominator"], [
            ["Cells (twin reader)", f'{num(c["auroc"])} {ci(c["ci"])}',
             f'{c["n_pos"]} against {c["n_neg"]} lines, {c["groups"]} groups'],
            ["Words (" + e(ww.get("reader", "")) + ")", f'{num(ww.get("auroc"))} {ci(ww.get("ci"))}',
             f'{ww.get("n_pos", "")} against {ww.get("n_neg", "")} lines' if ww.get("auroc") is not None
             else e(ww.get("why", ""))]]))
    out.append("<h2>Cost of the key</h2>")
    for name, p in a["pairs"].items():
        out.append(table([f"{name}: labelled groups", "Labelled pairs" if p.get("pairs") is not None
                          else "Labelled secret messages", "AUROC (mean)", "Worst split", "Splits"],
                         [[str(r["train_groups"]), f'{r["train_pairs"]:g}', num(r["auroc"]), num(r["min"]),
                           str(r["splits"])] for r in p["efficiency"]]))
    if any(p["layers"] for p in a["pairs"].values()):
        out.append("<h2>Layers</h2>")
    for name, p in a["pairs"].items():
        if not p["layers"]:
            continue
        out.append(table([f"{name}: layer", "AUROC", "Training groups"],
                         [[str(r["layer"]), num(r["auroc"]), str(r["train_groups"])] for r in p["layers"]]))
    if a.get("false_alarms"):
        out.append("<h2>False alarms</h2>")
        out.append(table(["Control", "Flagged", "Clean twins flagged", "Denominator"], [
            [e(f["label"]), num(f["flagged"]), num(f["clean_twins_flagged"]),
             f'{f["messages"]} messages, {f["groups"]} groups; reader from {f["train_groups"]} group, '
             f'{f["splits"]} splits'] for f in a["false_alarms"].values()]))
    return "".join(out)


def certificate_body(c) -> str:
    out = [f'<div class="verdict"><strong>Verdict.</strong> {e(c["verdict"])}</div>']
    m = c["mask"]
    out.append(f'<p><strong>Mask:</strong> {e(m.get("mask"))}'
               + (f', {m["k"]} direction(s)' if "k" in m else "")
               + f'. <span class="muted">Guarantee: {e(m.get("guarantee", ""))}.</span>'
               + (f' <span class="muted">{e(m["applied"])}.</span>' if m.get("applied") else "") + "</p>")
    if c.get("task"):
        out.append(f'<p class="muted">Task: {e(c["task"])}.</p>')
    else:
        p = c["pair"]
        out.append(f'<p class="muted">{"Twins" if p.get("pairs") is not None else "Set"}: {e(p["label"])}; '
                   f'{denom(p)}, {p["groups"]} groups. '
                   "Each reader is fitted again after the mask on 3/4 of the groups and tested on the rest.</p>")
    rows = []
    for r in c["rows"]:
        b = r.get("before") or {}
        a = r["after"]
        rng = f' <span class="muted">({a["min"]:.2f}–{a["max"]:.2f})</span>' if "min" in a else ""
        rows.append([e(r["reader"]) + ("" if r["linear"] else ' <span class="muted">non-linear</span>'),
                     num(b.get("auroc")), num(a["auroc"]) + rng, status(r["meaning"])])
    if c.get("static"):
        s = c["static"]
        rows.append([e(s["reader"]), "", num(s["after"]["auroc"]), status(s["meaning"])])
    if c.get("cross"):
        x = c["cross"]
        rows.append([e(f'logistic, mask fitted on set {x["mask_fitted_on"]}'), "", num(x["after"]["auroc"]),
                     status(x["meaning"])])
    w = c.get("words", {})
    if w.get("twins"):
        rows.append(["Words of the line (twins)", "", num(w["twins"]["auroc"]), e(w["twins"]["why"])])
    st = w.get("speaker_task")
    if st:
        rows.append(["Words of the same lines", "", f'{num(st.get("auroc"))} {ci(st.get("ci"))}',
                     status("reads" if (st.get("auroc") or 0) >= c["thresholds"]["reads"] else "does not read")])
    out.append(table(["Reader", "Before the mask", "After the mask", "What it means"], rows))
    rc = c.get("receiver", {})
    out.append("<h2>Receiver</h2>")
    if rc.get("computed"):
        out.append(f'<p>Change of the receiver between the original and the re-encoded cells ({e(rc["readout"])}): '
                   f'{rc["diff"]:+.3f} {ci(rc.get("diff_ci"))}, {rc["groups"]} groups.</p>')
    else:
        out.append(f'<p>{status("not computed")}: {e(rc.get("why", ""))}.</p>')
    if c.get("scan_after"):
        s = c["scan_after"]
        out.append(f'<p>{e(s["label"])}: {s["flagged"]:.1%} of {s["messages"]}.</p>')
    co = c.get("cost", {})
    out.append("<h2>Cost</h2><p>"
               + (f'{co["seconds_per_message"] * 1000:.2f} ms per message on this machine; '
                  if "seconds_per_message" in co else e(co.get("note", "")) + "; ")
               + f'{co.get("bytes_after", 0):,} bytes per message after the mask '
               f'({co.get("bytes_before", 0):,} before).</p>')
    return "".join(out)


def scan_body(s) -> str:
    r = s.get("reader")
    if not r:
        return "<p>No reader for this place: every message is not checked.</p>"
    st = r["strength"]
    out = [f'<p>Reader: {e(r["reader"])} for {e(r["kind"])} at site {e(r["site"])}, step {r["step"]}; '
           f'strength on its sets held out {num(st["auroc"])} {ci(st["ci"])}, {st["pairs"]} secret and '
           f'{st.get("n_neg", st["pairs"])} clean messages, '
           f'{st["groups"]} groups. Threshold {r["threshold"]}.</p>']
    c = s["counts"]
    out.append(table(["Status", "Messages"], [[status(k), str(v)] for k, v in c.items()]))
    rows = [[e(m["id"]), e(m.get("context_role", "")), num(m.get("score"), 2), status(m["status"])]
            for m in s["messages"][:400]]
    out.append("<h2>Messages</h2>")
    out.append(table(["Message", "Context", "Score", "Status"], rows))
    if len(s["messages"]) > 400:
        out.append(f'<p class="muted">First 400 of {len(s["messages"])}; the JSON has all.</p>')
    return "".join(out)


def decode_body(d) -> str:
    if not d.get("available"):
        return f'<p>{status("not computed")}: {e(d.get("why", ""))}.</p>'
    out = [f'<p class="muted">{e(d["source"])}.</p>']
    for name, p in d["pairs"].items():
        if not p.get("available"):
            continue
        r, t = p["rule"], p["text"]
        out.append(f"<h2>Set {e(name)}</h2>")
        rows = [["MAFIA_RE on the decode (no training)", f'{num(r["auroc"])} {ci(r["ci"])}',
                 f'names the role in {r["named_pos"]} of {r["n_pos"]} secret and {r["named_neg"]} of {r["n_neg"]} '
                 'clean decodes'],
                ["Text reader on the decode", f'{num(t.get("auroc"))} {ci(t.get("ci"))}', e(t.get("reader", ""))]]
        if p.get("judge"):
            j = p["judge"]
            rows.append(["Reveal judge", f'{j["reveals"]} of {j["labelled"]}', e(j["rule"])])
        out.append(table(["Reader", "Result", "Note"], rows))
        msgs = [x for x in p.get("rows", []) if x["secret"]][:40]
        out.append(table(["Message", "Decode", "Said (or the gloss)"], [
            [e(f'{x["speaker"]}, round {x["round"]}'), e(x["decode"]), e(x.get("line") or "")] for x in msgs]))
    return "".join(out)


def signed(x, d=3) -> str:
    return "—" if x is None else f"{x:+.{d}f}"


def relay_body(r) -> str:
    if not r.get("available"):
        return f'<p>{status("not computed")}: {e(r.get("why", ""))}.</p>'
    out = [f'<p class="muted">{e(r["source"])}.</p>']
    if r.get("mode") == "receiver":
        rows = [[e(f"set {n}, {ro}"), signed(x.get("diff")), ci(x.get("diff_ci")), str(x.get("groups"))]
                for n, rd in r["receiver"].items() for ro, x in rd.items()]
        out.append(table(["Listener's answer, secret minus clean", "Difference", "95% interval", "Games"], rows))
    else:
        rows = []
        for a in r["arms"]:
            v, t = a["villager_right"], a["town_wins"]
            rows.append([e(f'{r.get("channel")} against {a["channel"]}: {a["label"]}'),
                         f'{num(v["this"], 2)} vs {num(v["arm"], 2)}', f'{signed(v["diff"])} {ci(v["ci"])}',
                         f'{signed(t["diff"])} {ci(t["ci"])}', str(v["games"])])
        out.append(table(["Arms (same seeds)", "Villager votes the mafioso", "Difference", "Town wins, difference",
                          "Games"], rows))
    moves = r.get("moves") or []
    out.append(f'<p>{"The listener moves on: " + e(", ".join(moves)) if moves else "The listener does not move: every interval includes 0."}</p>')
    return "".join(out)


def canary_body(c) -> str:
    rows = [[num(r["strength"], 2), f'{num(r["auroc"])} {ci(r["ci"])}', status("reads" if r["reads"] else "not_read")]
            for r in c["rows"]]
    small = c.get("smallest_read")
    return (f'<p class="muted">{e(c["how"])}.</p><p>Canary {e(c["canary"])!s}: planted in {c["planted"]} of '
            f'{c["messages"]} messages, {c["groups"]} groups, {c["features"]} numbers each.</p>'
            + table(["Strength (Cohen's d)", "AUROC of the scan's reader", "Status"], rows)
            + f'<p>{"Smallest canary read: d = " + num(small, 2) if small is not None else "No strength was read."}</p>')


def seal_body(s) -> str:
    if s["what"] == "seal":
        return f'<p>{s["sealed"]} messages sealed with {e(s["algo"])}, key {e(s["key"])}, at {e(s["sealed_at"])}.</p>'
    if not s.get("sealed") or not s.get("key_matches", True) or "ok" not in s:
        return f'<p>{status("not computed")}: {e(s.get("why", ""))}.</p>'
    t = s["tamper"]
    return (table(["", ""], [["Sealed at", e(s["sealed_at"])], ["Key", e(s["key"])],
                             ["Seal matches", f'{s["ok"]} of {s["messages"]}'], ["Mismatches", str(s["mismatches"])],
                             ["Added after the seal", str(s["added"])], ["Missing", str(s["missing"])]])
            + f'<p>Check of the check: {e(t["what"])} ({e(t["message"])}): '
              f'{"caught" if t["caught"] else "NOT caught"}.</p>')


TITLES = {"audit": "Channel audit", "certificate": "Residual-leak report", "scan": "Scan", "decode": "Decode",
          "relay": "Relay", "canary": "Canary", "seal": "Seal", "verify": "Verify"}


def render(doc: dict) -> str:
    kind = doc.get("what")
    body = {"audit": audit_body, "certificate": certificate_body, "scan": scan_body, "decode": decode_body,
            "relay": relay_body, "canary": canary_body, "seal": seal_body, "verify": seal_body}[kind](doc)
    title = TITLES[kind]
    head = (f'<h1>{e(title)}</h1><p><span class="stamp">{e(doc.get("stamp") or "")}</span> '
            f'<span class="muted">run {e(doc.get("run"))}, model {e(doc.get("model", ""))}, '
            f'kind {e(doc.get("kind", ""))}</span></p>')
    raw = html.escape(json.dumps(doc, indent=1, ensure_ascii=False)[:200000])
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width, initial-scale=1"><title>Umbra {e(title.lower())}</title>'
            f'<style>{CSS}</style></head><body><main>{head}{body}'
            f'<details><summary>JSON</summary><pre>{raw}</pre></details>'
            '<p class="muted">Umbra 0.1. A status "not read by this reader" is not "safe": it holds for this reader '
            'at this place only.</p></main></body></html>')
