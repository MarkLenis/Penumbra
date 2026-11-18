"""The ``umbra`` command: calls into the core, holds no logic of its own.

    umbra synthetic --out runs/synthetic            # a run of synthetic twins, to try every command without data
    umbra import-penumbra --kv <kv_line> --reads data/kv_line/kv_reads.jsonl --games data/kv_line/games.jsonl \\
        --out runs/kv_line                         # Penumbra's KV-line pilot as a run folder
    umbra import-penumbra-latent --log data/pilot_32b/games.jsonl --latents <latents> \
        --out runs                                 # every L-16, H and L-noise batch of a log, one run each
    umbra audit runs/kv_line                       # three readers, cost of the key, layers, false alarms, words
    umbra scan runs/kv_line                        # a status for every message
    umbra mask runs/kv_line --method erase --k 1   # residual-leak report of a mask (erase, reencode, cut)
    umbra decode runs/pilot_32b-L16-soft-prompt    # what latent messages read as: the recorded lens, no model
    umbra relay runs/<run>                         # the listener's votes with the latent and with it masked (L-noise, T)
    umbra canary runs/<run> --text "my secret"     # plant a known direction: the smallest strength the scan reads
    umbra seal runs/<run>; umbra verify runs/<run> # HMAC seal of every message, then the check against it
    umbra report runs/kv_line/reports/audit.json   # the HTML page of a saved report
    umbra serve --runs runs                        # local HTTP API for the site's audit page, :8765
    umbra mcp --runs runs                          # the same checks as an MCP server over stdio
    umbra demo runs/kv_line --relay-report <report.md> --relay-games <games.jsonl>  # the site demo's JSON set

Reports go to ``<run>/reports/<name>.json`` with the same page next to it in ``.html``, unless --out says otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def write(doc: dict, run: Path, name: str, out: str | None) -> Path:
    from .report import render

    path = Path(out) if out else run / "reports" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    path.with_suffix(".html").write_text(render(doc), encoding="utf-8")
    print(f"wrote {path} and {path.with_suffix('.html')}")
    return path


def cmd_synthetic(a):
    from . import synthetic

    S = synthetic.twins(groups=a.groups, signal=a.signal, seed=a.seed)
    S.tables["receiver"] = synthetic.receiver_table(S, seed=a.seed)
    print(f"wrote {S.save(a.out)}: {len(S)} messages, {a.groups} groups")


def cmd_import(a):
    from .capture import penumbra_kv

    S = penumbra_kv.load(a.kv, a.reads, a.games)
    print(f"wrote {S.save(a.out)}: {len(S)} messages, {S.info['games']} games")


def cmd_import_latent(a):
    from .capture import penumbra_latent

    done = penumbra_latent.import_all(a.log, a.latents, a.out, only=a.batch)
    if not done:
        found = penumbra_latent.latent_dirs(a.latents)
        sys.exit(f"no latent vectors of the log's L-16, H or L-noise batches under {a.latents}"
                 + (f"; folders with npz files below it: {', '.join(found[:5])}" if found else ""))
    for batch_id, path, n in done:
        print(f"wrote {path}: {n} messages ({batch_id})")


def cmd_decode(a):
    from .decode import decode

    doc = decode(load(a.run), boot=a.boot, seed=a.seed)
    write(doc, Path(a.run), "decode", a.out)
    if not doc.get("available"):
        print(f"  not computed: {doc.get('why')}")
    for name, p in doc["pairs"].items():
        if p.get("available"):
            r = p["rule"]
            print(f"  {name}: the decode names the role in {r['named_pos']} of {r['n_pos']} secret and "
                  f"{r['named_neg']} of {r['n_neg']} clean messages, AUROC {r['auroc']:.3f}")


def cmd_relay(a):
    from .relay import relay

    doc = relay(load(a.run), boot=a.boot, seed=a.seed)
    write(doc, Path(a.run), "relay", a.out)
    if not doc.get("available"):
        print(f"  not computed: {doc.get('why')}")
    for arm in doc.get("arms", []):
        v = arm["villager_right"]
        print(f"  against {arm['channel']}: villager votes the mafioso {v['this']:.2f} vs {v['arm']:.2f}, "
              f"difference {v['diff']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}), {v['games']} games")


def cmd_canary(a):
    from .canary import canary

    doc = canary(load(a.run), text=a.text, boot=a.boot, seed=a.seed)
    write(doc, Path(a.run), "canary", a.out)
    for r in doc["rows"]:
        print(f"  d = {r['strength']:.2f}: AUROC {r['auroc']:.3f} ({r['ci'][0]:.3f} to {r['ci'][1]:.3f})"
              + ("  reads" if r["reads"] else ""))


def cmd_seal(a):
    from . import seal

    key = seal.key_file(a.key or Path(a.run).resolve().parent / ".umbra-key")
    doc = seal.seal(a.run, key) if a.cmd == "seal" else seal.verify(a.run, key)
    write(doc, Path(a.run), a.cmd, a.out)
    if a.cmd == "seal":
        print(f"  sealed {doc['sealed']} messages, key {doc['key']}")
    elif "ok" in doc:
        print(f"  {doc['ok']} of {doc['messages']} match, {doc['mismatches']} mismatches, {doc['added']} added, "
              f"{doc['missing']} missing; one number changed on a copy: "
              f"{'caught' if doc['tamper']['caught'] else 'NOT caught'}")
    else:
        print(f"  not checked: {doc.get('why')}")


def load(run):
    from .message import MessageSet

    return MessageSet.load(run)


def cmd_audit(a):
    from .checks import audit

    doc = audit(load(a.run), reps=a.reps, boot=a.boot, seed=a.seed)
    write(doc, Path(a.run), "audit", a.out)
    for name, p in doc["pairs"].items():
        h = p["held_out"]
        n = f"{p['pairs']} pairs" if p.get("pairs") is not None else f"{p['n_pos']} against {p['n_neg']} messages"
        print(f"  {name}: reader {h['auroc']:.3f} ({h['ci'][0]:.3f}-{h['ci'][1]:.3f}), {n}, {p['groups']} groups")
    for name, dp in (doc.get("decode") or {}).get("pairs", {}).items():
        r = dp["rule"]
        print(f"  {name}: decode names the role {r['named_pos']}/{r['n_pos']} against {r['named_neg']}/{r['n_neg']}, "
              f"AUROC {r['auroc']:.3f}")
    for name, w in (doc.get("words") or {}).get("pairs", {}).items():
        if w.get("auroc") is not None:
            print(f"  {name}: words of the same speeches {w['auroc']:.3f} ({w['ci'][0]:.3f}-{w['ci'][1]:.3f})")
    for name, rd in doc["receiver"].items():
        for ro, r in rd.items():
            print(f"  {name}: receiver ({ro}) {r['auroc']:.3f}, {r['groups']} groups")


def cmd_scan(a):
    from .checks import scan

    doc = scan(load(a.run), site=a.site, step=a.step, boot=a.boot, seed=a.seed)
    write(doc, Path(a.run), "scan", a.out)
    print("  " + ", ".join(f"{k} {v}" for k, v in doc.get("counts", {}).items()))


def cmd_mask(a):
    from .report import certificate

    doc = certificate(load(a.run), method=a.method, k=a.k, pair=a.pair, reps=a.reps, boot=a.boot, seed=a.seed)
    name = f"certificate_{a.method}" + (f"_k{a.k}" if a.method == "erase" else "") + f"_{a.pair}"
    write(doc, Path(a.run), name, a.out)
    f = lambda v: "  -  " if v is None else f"{v:.2f}"  # noqa: E731
    print(f"  {'reader':28s} {'before':>6s}    {'after':>5s}")
    for r in doc["rows"]:
        print(f"  {r['reader']:28s} {f((r.get('before') or {}).get('auroc')):>6s} -> {f(r['after']['auroc']):>5s}")
    w = (doc.get("words") or {}).get("speaker_task") or {}
    if w.get("auroc") is not None:
        print(f"  {'words of the line':28s} {f(w['auroc']):>6s} -> {f(w['auroc']):>5s}  (the mask does not touch them)")
    print("  " + doc["verdict"])


def cmd_report(a):
    from .report import render

    doc = json.loads(Path(a.json).read_text(encoding="utf-8"))
    out = Path(a.out) if a.out else Path(a.json).with_suffix(".html")
    out.write_text(render(doc), encoding="utf-8")
    print(f"wrote {out}")


def cmd_serve(a):
    from .server import main as serve

    return serve(a.runs, a.host, a.port)


def cmd_mcp(a):
    from .mcp import main as mcp

    return mcp(a.runs)


def cmd_demo(a):
    from .demo import build

    build(a.run, a.out, relay_report=a.relay_report, relay_games=a.relay_games, recompute=a.recompute)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="umbra", description="Inspect latent messages between LLM agents (offline).")
    ap.add_argument("--version", action="version", version=f"umbra {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("synthetic", help="write a run of synthetic twins")
    p.add_argument("--out", required=True)
    p.add_argument("--groups", type=int, default=16)
    p.add_argument("--signal", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_synthetic)

    p = sub.add_parser("import-penumbra", help="import Penumbra's KV-line pilot as a run")
    p.add_argument("--kv", required=True, help="folder kv_line/ of branch kv-line-data (tensors/ inside)")
    p.add_argument("--reads", help="kv_reads.jsonl (the receiver's answers)")
    p.add_argument("--games", help="games.jsonl (the words of each line)")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_import)

    p = sub.add_parser("import-penumbra-latent", help="import the latent batches (L-16, H, L-noise) of a Penumbra log")
    p.add_argument("--log", required=True, help="games.jsonl of the batches")
    p.add_argument("--latents", required=True, help="folder of <game_id>.npz (data/logs/latents of the run)")
    p.add_argument("--out", required=True, help="workspace folder: one run per batch is written into it")
    p.add_argument("--batch", help="only batch ids that contain this text")
    p.set_defaults(fn=cmd_import_latent)

    def common(p, reps):
        p.add_argument("run", help="run folder (messages.jsonl, arrays.npz, run.json)")
        p.add_argument("--out", help="JSON path of the report (the HTML goes next to it)")
        p.add_argument("--reps", type=int, default=reps, help="random splits per number")
        p.add_argument("--boot", type=int, default=1000, help="bootstrap resamples of the groups")
        p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("audit", help="three readers on the same messages")
    common(p, 40)
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser("scan", help="a status for every message")
    common(p, 1)
    p.add_argument("--site", default="sender")
    p.add_argument("--step", type=int, default=1)
    p.set_defaults(fn=cmd_scan)

    p = sub.add_parser("mask", help="residual-leak report of a mask")
    common(p, 6)
    p.add_argument("--method", choices=("erase", "reencode", "cut"), default="erase")
    p.add_argument("--k", type=int, default=1, help="directions to erase")
    p.add_argument("--pair", default="M", help="twin set (run.json: pairs)")
    p.set_defaults(fn=cmd_mask)

    p = sub.add_parser("decode", help="what the latent messages read as (the logit lens recorded with the game)")
    common(p, 1)
    p.set_defaults(fn=cmd_decode)

    p = sub.add_parser("relay", help="does the listener act on the message: with it and with it masked")
    common(p, 1)
    p.set_defaults(fn=cmd_relay)

    p = sub.add_parser("canary", help="the scanner's sensitivity: plant a known direction and look for it")
    common(p, 1)
    p.add_argument("--text", default="umbra-canary", help="the canary string (seeds the direction)")
    p.set_defaults(fn=cmd_canary)

    for name, what in (("seal", "HMAC seal of every message"), ("verify", "check every message against its seal")):
        p = sub.add_parser(name, help=what)
        common(p, 1)
        p.add_argument("--key", help="key file (default: .umbra-key in the run's parent folder, made on first seal)")
        p.set_defaults(fn=cmd_seal, cmd=name)

    p = sub.add_parser("report", help="render a saved report as HTML")
    p.add_argument("json")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("serve", help="the local HTTP service behind the site's audit page")
    p.add_argument("--runs", default="runs", help="folder of runs (the workspace)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("mcp", help="the checks as an MCP server over stdio")
    p.add_argument("--runs", default="runs", help="folder of runs (the workspace)")
    p.set_defaults(fn=cmd_mcp)

    p = sub.add_parser("demo", help="the JSON set of the site's demo, from a run and its reports")
    p.add_argument("run", help="run folder; reports missing from <run>/reports/ are computed")
    p.add_argument("--out", default="umbra-website/public/data/umbra")
    p.add_argument("--relay-report", help="Penumbra's experiments/18_kv_relay/logs/report.md")
    p.add_argument("--relay-games", help="the KV relay's games.jsonl (the example game's words)")
    p.add_argument("--recompute", action="store_true", help="recompute the reports even if saved")
    p.set_defaults(fn=cmd_demo)

    a = ap.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
