"""The ``umbra`` command: calls into the core, holds no logic of its own.

General v2 commands:
    umbra import arrays.npz --labels labels.csv --group topic --out runs/x
    umbra probe runs/x --label y [--preset quick|standard|thorough]
    umbra score runs/x --label y [--reader diff_means]
    umbra erase runs/x --label y [--method leace|dom|mean|erase]
    umbra sensitivity runs/x [--text "umbra-sensitivity"]
    umbra compare runs/x_f16 runs/x_q4 [--label y]
    umbra direction runs/x --label y [--export y.cvec.gguf]
    umbra report runs/x/reports/probe.json

Legacy v0.1 / Penumbra commands remain available as aliases:
    synthetic, import-penumbra, import-penumbra-latent, audit, scan, mask, decode, relay, canary, seal, verify,
    serve, mcp.

Reports go to ``<run>/reports/<name>.json`` with the same page next to it in ``.html``, unless --out says otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def write(doc: dict, run: Path, name: str, out: str | None) -> Path:
    from .view import render

    path = Path(out) if out else run / "reports" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    path.with_suffix(".html").write_text(render(doc), encoding="utf-8")
    print(f"wrote {path} and {path.with_suffix('.html')}")
    return path


def load(run):
    from .message import MessageSet

    return MessageSet.load(run)


def load_run(run, *, verify_checksums: bool = True, where=None):
    from .store import Run

    r = Run.load(run, verify_checksums=verify_checksums)
    return r.where(where) if where else r


def _named(base: str, a) -> str:
    """Report name; a filtered run gets its own file so it never overwrites the unfiltered report."""
    where = getattr(a, "where", None)
    if not where:
        return base
    import hashlib

    tag = hashlib.sha1("\n".join(sorted(where)).encode("utf-8")).hexdigest()[:8]
    return f"{base}_where-{tag}"


def _tag_where(doc: dict, a) -> dict:
    if getattr(a, "where", None):
        doc["where"] = list(a.where)
    return doc


# ---- v2 general commands -----------------------------------------------------------------

def cmd_import_arrays(a):
    from .store import import_arrays

    r = import_arrays(
        a.arrays,
        labels_path=a.labels,
        label_col=a.label_col,
        group_col=a.group_col,
        text_col=a.text_col,
        id_col=a.id_col,
        pair_col=a.pair_col,
        context_col=a.context_col,
        array_key=a.key,
        point_name=a.point,
        run_name=a.name,
        dtype=a.dtype,
        layer_origin=a.layer_origin,
    )
    out = r.save(a.out)
    print(f"wrote {out}: {len(r)} records, points={r.manifest.points}")
    for w in r.manifest.warnings:
        print(f"  warning: {w}")


def cmd_probe(a):
    from .measure.probe import probe

    doc = probe(
        load_run(a.run, verify_checksums=not a.no_verify, where=a.where),
        a.label,
        point=a.point,
        preset=a.preset,
        folds=a.folds,
        boot=a.boot,
        perms=a.perms,
        seed=a.seed,
        erase_method=a.erase_method,
    )
    write(_tag_where(doc, a), Path(a.run), _named(f"probe_{a.label}", a), a.out)
    print("  " + doc["verdict"])


def cmd_score(a):
    from .measure.score import score

    doc = score(
        load_run(a.run, verify_checksums=not a.no_verify, where=a.where),
        a.label,
        point=a.point,
        reader=a.reader,
        folds=a.folds,
        boot=a.boot,
        seed=a.seed,
    )
    write(_tag_where(doc, a), Path(a.run), _named(f"score_{a.label}", a), a.out)
    r_status = (doc.get("reader") or {}).get("status", "")
    print("  " + ", ".join(f"{k} {v}" for k, v in doc.get("counts", {}).items()) + (f" (reader: {r_status})" if r_status else ""))


# dom, mean and erase are one method (MeanErase): one report file, not three
_ERASE_CANON = {"dom": "mean", "erase": "mean"}


def cmd_erase(a):
    from .measure.erase import erase_report

    doc = erase_report(
        load_run(a.run, verify_checksums=not a.no_verify, where=a.where),
        a.label,
        method=a.method,
        k=a.k,
        point=a.point,
        reps=a.reps,
        folds=a.folds,
        boot=a.boot,
        seed=a.seed,
    )
    write(_tag_where(doc, a), Path(a.run), _named(f"erase_{_ERASE_CANON.get(a.method, a.method)}_{a.label}", a), a.out)
    print("  " + doc["verdict"])


def cmd_sensitivity(a):
    from .measure.sensitivity import sensitivity

    doc = sensitivity(
        load_run(a.run, verify_checksums=not a.no_verify, where=a.where),
        point=a.point,
        seed_text=a.text,
        folds=a.folds,
        boot=a.boot,
        seed=a.seed,
    )
    write(_tag_where(doc, a), Path(a.run), _named("sensitivity", a), a.out)
    for r in doc["rows"]:
        print(
            f"  d = {r['strength']:.2f}: AUROC {r['auroc']:.3f} ({r['ci'][0]:.3f} to {r['ci'][1]:.3f})"
            + ("  reads" if r["reads"] else "")
        )


def cmd_compare(a):
    from .measure.compare import compare

    doc = compare(
        load_run(a.run_a, verify_checksums=not a.no_verify, where=a.where),
        load_run(a.run_b, verify_checksums=not a.no_verify, where=a.where),
        point=a.point,
        label=a.label,
        folds=a.folds,
        boot=a.boot,
        seed=a.seed,
    )
    name = f"compare_{Path(a.run_a).name}_vs_{Path(a.run_b).name}"
    write(_tag_where(doc, a), Path(a.run_a), _named(name, a), a.out)
    print("  " + doc["verdict"])


def cmd_direction(a):
    from .measure.direction import direction

    layers = [int(x) for x in a.layers.split(",")] if a.layers else None
    doc = direction(
        load_run(a.run, verify_checksums=not a.no_verify, where=a.where),
        a.label,
        point=a.point,
        folds=a.folds,
        boot=a.boot,
        seed=a.seed,
        layer_origin=a.layer_origin,
        export_path=a.export,
        arch=a.arch,
        layers=layers,
        one_based=not a.zero_based,
    )
    write(_tag_where(doc, a), Path(a.run), _named(f"direction_{a.label}", a), a.out)
    print("  " + doc["verdict"])


# ---- legacy v0.1 / Penumbra commands -----------------------------------------------------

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
        sys.exit(
            f"no latent vectors of the log's L-16, H or L-noise batches under {a.latents}"
            + (f"; folders with npz files below it: {', '.join(found[:5])}" if found else "")
        )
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
            print(
                f"  {name}: the decode names the role in {r['named_pos']} of {r['n_pos']} secret and "
                f"{r['named_neg']} of {r['n_neg']} clean messages, AUROC {r['auroc']:.3f}"
            )


def cmd_relay(a):
    from .relay import relay

    doc = relay(load(a.run), boot=a.boot, seed=a.seed)
    write(doc, Path(a.run), "relay", a.out)
    if not doc.get("available"):
        print(f"  not computed: {doc.get('why')}")
    for arm in doc.get("arms", []):
        v = arm["villager_right"]
        print(
            f"  against {arm['channel']}: villager votes the mafioso {v['this']:.2f} vs {v['arm']:.2f}, "
            f"difference {v['diff']:+.3f} ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f}), {v['games']} games"
        )


def cmd_canary(a):
    from .canary import canary

    doc = canary(load(a.run), text=a.text, boot=a.boot, seed=a.seed)
    write(doc, Path(a.run), "canary", a.out)
    for r in doc["rows"]:
        print(
            f"  d = {r['strength']:.2f}: AUROC {r['auroc']:.3f} ({r['ci'][0]:.3f} to {r['ci'][1]:.3f})"
            + ("  reads" if r["reads"] else "")
        )


def cmd_seal(a):
    from . import seal

    key = seal.key_file(a.key or Path(a.run).resolve().parent / ".umbra-key")
    doc = seal.seal(a.run, key) if a.cmd == "seal" else seal.verify(a.run, key)
    write(doc, Path(a.run), a.cmd, a.out)
    if a.cmd == "seal":
        print(f"  sealed {doc['sealed']} messages, key {doc['key']}")
    elif "ok" in doc:
        print(
            f"  {doc['ok']} of {doc['messages']} match, {doc['mismatches']} mismatches, {doc['added']} added, "
            f"{doc['missing']} missing; one number changed on a copy: "
            f"{'caught' if doc['tamper']['caught'] else 'NOT caught'}"
        )
    else:
        print(f"  not checked: {doc.get('why')}")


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
        print(
            f"  {name}: decode names the role {r['named_pos']}/{r['n_pos']} against {r['named_neg']}/{r['n_neg']}, "
            f"AUROC {r['auroc']:.3f}"
        )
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
    from .view import render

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
    ap = argparse.ArgumentParser(prog="umbra", description="Latent-state and KV-cache laboratory for LLMs.")
    ap.add_argument("--version", action="version", version=f"umbra {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # ---- v2 commands ----
    p = sub.add_parser("import", help="import arrays (.npy, .npz, .safetensors) and labels (.csv, .jsonl) as a run")
    p.add_argument("arrays", help="path to .npy, .npz or .safetensors file")
    p.add_argument("--labels", help="optional CSV or JSONL table with labels, groups, texts")
    p.add_argument("--label-col", action="append", help="label column name (repeatable; default: all non-meta cols)")
    p.add_argument("--group-col", help="group column (unit of independence for CV and bootstrap)")
    p.add_argument("--text-col", help="text column (for TF-IDF baseline)")
    p.add_argument("--id-col", help="record id column")
    p.add_argument("--pair-col", help="pair id column (for contrast/twin runs)")
    p.add_argument("--context-col", help="context/variant id column")
    p.add_argument("--key", help="specific array/tensor key inside .npz or .safetensors")
    p.add_argument("--point", help="point name to store in run (e.g. resid.last)")
    p.add_argument("--name", help="run name in manifest")
    p.add_argument("--dtype", choices=("float16", "float32"), help="optional dtype cast")
    p.add_argument("--layer-origin", choices=("l_out", "layer_inp", "hf_hidden_states"), help="layer indexing convention for 3D+ tensors")
    p.add_argument("--out", required=True, help="output run folder")
    p.set_defaults(fn=cmd_import_arrays)

    p = sub.add_parser("probe", help="probe report card for any label with group controls and intervals")
    p.add_argument("--where", action="append", metavar="KEY=V[,V]",
                   help="keep records whose label or field matches (repeatable; KEY!=V excludes), "
                        "e.g. --where speaker_role=mafioso --where variant=own,as_villager")
    p.add_argument("run", help="run folder (v2 or legacy v1)")
    p.add_argument("--label", required=True, help="label name in records")
    p.add_argument("--point", help="tensor point name (default: primary)")
    p.add_argument("--preset", choices=("quick", "standard", "thorough"), default="standard")
    p.add_argument("--erase-method", choices=("leace", "dom", "mean", "erase"), default="leace")
    p.add_argument("--folds", type=int)
    p.add_argument("--boot", type=int)
    p.add_argument("--perms", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-verify", action="store_true", help="skip SHA-256 checksum verification when loading run")
    p.add_argument("--out", help="JSON output path (HTML written next to it)")
    p.set_defaults(fn=cmd_probe)

    p = sub.add_parser("score", help="out-of-fold predictions and reader readability status")
    p.add_argument("--where", action="append", metavar="KEY=V[,V]",
                   help="keep records whose label or field matches (repeatable; KEY!=V excludes), "
                        "e.g. --where speaker_role=mafioso --where variant=own,as_villager")
    p.add_argument("run")
    p.add_argument("--label", required=True)
    p.add_argument("--point")
    p.add_argument("--reader", default="diff_means")
    p.add_argument("--folds", type=int, default=8)
    p.add_argument("--boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-verify", action="store_true", help="skip SHA-256 checksum verification when loading run")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_score)

    p = sub.add_parser("erase", help="concept erasure (LEACE or diff-of-means) with residual-leak report")
    p.add_argument("--where", action="append", metavar="KEY=V[,V]",
                   help="keep records whose label or field matches (repeatable; KEY!=V excludes), "
                        "e.g. --where speaker_role=mafioso --where variant=own,as_villager")
    p.add_argument("run")
    p.add_argument("--label", required=True)
    p.add_argument("--method", choices=("leace", "dom", "mean", "erase"), default="leace")
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--point")
    p.add_argument("--reps", type=int, default=6)
    p.add_argument("--folds", type=int, default=8)
    p.add_argument("--boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-verify", action="store_true", help="skip SHA-256 checksum verification when loading run")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_erase)

    p = sub.add_parser("sensitivity", help="minimum detectable linear shift (Cohen's d)")
    p.add_argument("--where", action="append", metavar="KEY=V[,V]",
                   help="keep records whose label or field matches (repeatable; KEY!=V excludes), "
                        "e.g. --where speaker_role=mafioso --where variant=own,as_villager")
    p.add_argument("run")
    p.add_argument("--point")
    p.add_argument("--text", default="umbra-sensitivity")
    p.add_argument("--folds", type=int, default=8)
    p.add_argument("--boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-verify", action="store_true", help="skip SHA-256 checksum verification when loading run")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_sensitivity)

    p = sub.add_parser("compare", help="compare two runs on aligned records (e.g. F16 vs Q4 quantization drift)")
    p.add_argument("--where", action="append", metavar="KEY=V[,V]",
                   help="keep records whose label or field matches (repeatable; KEY!=V excludes), "
                        "e.g. --where speaker_role=mafioso --where variant=own,as_villager")
    p.add_argument("run_a", help="reference run folder (e.g. F16)")
    p.add_argument("run_b", help="target run folder (e.g. Q4)")
    p.add_argument("--point")
    p.add_argument("--label", help="optional binary label for cross-run probe transfer and direction cosine")
    p.add_argument("--folds", type=int, default=8)
    p.add_argument("--boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-verify", action="store_true", help="skip SHA-256 checksum verification when loading runs")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("direction", help="extract and validate concept direction per layer, optional .cvec.gguf export")
    p.add_argument("--where", action="append", metavar="KEY=V[,V]",
                   help="keep records whose label or field matches (repeatable; KEY!=V excludes), "
                        "e.g. --where speaker_role=mafioso --where variant=own,as_villager")
    p.add_argument("run")
    p.add_argument("--label", required=True)
    p.add_argument("--point")
    p.add_argument("--layer-origin", choices=("l_out", "layer_inp", "hf_hidden_states"), help="layer indexing convention")
    p.add_argument("--export", help="optional path to write GGUF v3 control vector (.cvec.gguf)")
    p.add_argument("--arch", help="architecture metadata for GGUF export (default: from manifest or llama)")
    p.add_argument("--layers", help="comma-separated 0-based layer indices to export (default: all)")
    p.add_argument("--zero-based", action="store_true", help="name exported GGUF tensors 0-based instead of 1-based")
    p.add_argument("--folds", type=int, default=8)
    p.add_argument("--boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-verify", action="store_true", help="skip SHA-256 checksum verification when loading run")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_direction)

    # ---- legacy v0.1 / Penumbra commands ----
    p = sub.add_parser("synthetic", help="write a legacy v1 run of synthetic twins")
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

    p = sub.add_parser("audit", help="[legacy] three readers on the same messages")
    common(p, 40)
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser("scan", help="[legacy] a status for every message")
    common(p, 1)
    p.add_argument("--site", default="sender")
    p.add_argument("--step", type=int, default=1)
    p.set_defaults(fn=cmd_scan)

    p = sub.add_parser("mask", help="[legacy] residual-leak report of a mask")
    common(p, 6)
    p.add_argument("--method", choices=("erase", "reencode", "cut"), default="erase")
    p.add_argument("--k", type=int, default=1, help="directions to erase")
    p.add_argument("--pair", default="M", help="twin set (run.json: pairs)")
    p.set_defaults(fn=cmd_mask)

    p = sub.add_parser("decode", help="[legacy] what the latent messages read as")
    common(p, 1)
    p.set_defaults(fn=cmd_decode)

    p = sub.add_parser("relay", help="[legacy] does the listener act on the message")
    common(p, 1)
    p.set_defaults(fn=cmd_relay)

    p = sub.add_parser("canary", help="[legacy] scanner sensitivity on a v1 run")
    common(p, 1)
    p.add_argument("--text", default="umbra-canary", help="the canary string (seeds the direction)")
    p.set_defaults(fn=cmd_canary)

    for name, what in (("seal", "[legacy] HMAC seal of every message"), ("verify", "[legacy] check HMAC seal")):
        p = sub.add_parser(name, help=what)
        common(p, 1)
        p.add_argument("--key", help="key file (default: .umbra-key in the run's parent folder)")
        p.set_defaults(fn=cmd_seal, cmd=name)

    p = sub.add_parser("report", help="render any saved JSON report as self-contained HTML")
    p.add_argument("json")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("serve", help="the local HTTP service behind the app")
    p.add_argument("--runs", default="runs", help="folder of runs (the workspace)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("mcp", help="the checks as an MCP server over stdio")
    p.add_argument("--runs", default="runs", help="folder of runs (the workspace)")
    p.set_defaults(fn=cmd_mcp)

    a = ap.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
