"""The ``umbra`` command: calls into the core, holds no logic of its own.

    umbra synthetic --out runs/synthetic            # a run of synthetic twins, to try every command without data
    umbra import-penumbra --kv <kv_line> --reads data/kv_line/kv_reads.jsonl --games data/kv_line/games.jsonl \\
        --out runs/kv_line                         # Penumbra's KV-line pilot as a run folder
    umbra import-penumbra-latent --log data/pilot_32b/games.jsonl --latents <latents> \
        --out runs                                 # every L-16, H and L-noise batch of a log, one run each
    umbra audit runs/kv_line                       # three readers, cost of the key, layers, false alarms, words
    umbra scan runs/kv_line                        # a status for every message
    umbra mask runs/kv_line --method erase --k 1   # residual-leak report of a mask (erase, reencode, cut)
    umbra seal runs/kv_line                        # an HMAC tag on every message (key: runs/.umbra/seal.key)
    umbra verify runs/kv_line [--tamper 3]         # every message against its seal; --tamper changes one in memory
    umbra report runs/kv_line/reports/audit.json   # the HTML page of a saved report
    umbra serve --runs runs                        # local HTTP API for the site's audit page, :8765
    umbra mcp --runs runs                          # the same checks as an MCP server over stdio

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
    print("  " + doc["verdict"])


def cmd_seal(a):
    from . import seal

    run = Path(a.run)
    key = seal.load_key(a.key_dir or run.resolve().parent)
    doc = seal.seal(load(run), key)
    write(doc, run, "seal", a.out)
    print(f"  sealed {doc['messages']} messages, {doc['algo']}, key {doc['key_id']}")


def cmd_verify(a):
    from . import seal

    run = Path(a.run)
    p = run / "reports" / "seal.json"
    if not p.exists():
        sys.exit(f"{run} is not sealed: run  umbra seal {run}  first")
    key = seal.load_key(a.key_dir or run.resolve().parent, create=False)
    doc = seal.verify(load(run), key, json.loads(p.read_text(encoding="utf-8")), tamper=a.tamper)
    write(doc, run, "verify", a.out)
    if doc["tampered"]:
        print(f"  changed in memory: {doc['tampered']['id']} ({doc['tampered']['kind']}[0] "
              f"{doc['tampered']['before']:.6g} -> {doc['tampered']['after']:.6g})")
    print(f"  {doc['verdict']}" + (f": {', '.join(doc['mismatched'][:5])}" if doc["mismatched"] else ""))
    return 0 if doc["ok"] else 1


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

    p = sub.add_parser("seal", help="an HMAC-SHA256 tag on every message of a run")
    p.add_argument("run")
    p.add_argument("--key-dir", help="folder of .umbra/seal.key (default: the workspace, the run's parent)")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_seal)

    p = sub.add_parser("verify", help="check every message of a sealed run against its seal")
    p.add_argument("run")
    p.add_argument("--tamper", type=int, help="change one number of this message in memory first (a demonstration)")
    p.add_argument("--key-dir", help="folder of .umbra/seal.key (default: the workspace, the run's parent)")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_verify)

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

    a = ap.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
