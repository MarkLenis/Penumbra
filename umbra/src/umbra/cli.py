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


def _text_or_file(val: str) -> str:
    p = Path(val)
    if len(val) < 260 and p.is_file():
        return p.read_text(encoding="utf-8")
    return val


def _prompts_from_arg(val: str) -> list[str]:
    p = Path(val)
    if len(val) < 260 and p.is_file():
        return [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [val]


def _emit_doc(doc: dict, out: str | None, *, as_json: bool = False) -> None:
    if out:
        from .view import render

        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        path.with_suffix(".html").write_text(render(doc), encoding="utf-8")
        print(f"wrote {path} and {path.with_suffix('.html')}")
    elif as_json:
        print(json.dumps(doc, indent=2, ensure_ascii=False))


def _server_for(a):
    """The running ``umbra serve`` to send this command's model work to, or None to load the model here.

    One model in memory (plan v2.1, section 3.4): while ``umbra serve`` / ``umbra open`` runs, the commands
    that need a model ask it instead of loading a second copy. ``--no-server`` or ``UMBRA_SERVER=off``
    runs here; a ``mock`` model always runs here.
    """
    from .serve.client import discover, is_mock_model

    if getattr(a, "no_server", False) or is_mock_model(getattr(a, "model", None)):
        return None
    srv = discover()
    if srv is not None:
        print(f"(via umbra serve at {srv.url}; --no-server loads the model in this process)", file=sys.stderr)
        srv.ensure_model(
            a.model,
            n_ctx=getattr(a, "n_ctx", 4096),
            n_gpu_layers=0 if getattr(a, "cpu", False) else -1,
            flash_attn=bool(getattr(a, "flash_attn", False)),
        )
    return srv


def cmd_doctor(a):
    from .runtime import doctor

    srv = _server_for(a)
    if srv is not None:
        doc = srv.remote().run_doctor(
            model=a.model, seed=a.seed, n_ctx=a.n_ctx, n_gpu_layers=0 if a.cpu else -1, flash_attn=a.flash_attn
        )
    else:
        doc = doctor(
            a.model,
            n_ctx=a.n_ctx,
            n_gpu_layers=0 if a.cpu else -1,
            flash_attn=a.flash_attn,
            seed=a.seed,
        )
    _emit_doc(doc, a.out, as_json=a.json)
    if not a.json:
        status = str(doc.get("status") or ("pass" if doc.get("ok") else "fail")).upper()
        checks = doc.get("checks", [])
        n_run = [c for c in checks if not c.get("skipped")]
        n_ok = sum(1 for c in n_run if c.get("ok"))
        skipped = [c["name"] for c in checks if c.get("skipped")]
        skip_txt = f", skipped: {', '.join(skipped)}" if skipped else ""
        nf = doc.get("noise_floor")
        if isinstance(nf, dict):
            nf_val, nf_unit = nf.get("max_rel"), nf.get("unit")
        else:  # the server's doctor report keeps the number and its unit side by side
            nf_val, nf_unit = nf, doc.get("noise_floor_unit")
        print(
            f"doctor {status}: {n_ok}/{len(n_run)} checks passed{skip_txt}; "
            f"noise_floor={nf_val} ({nf_unit})"
        )
        for c in doc.get("checks", []):
            print(f"  [{'PASS' if c.get('ok') else 'FAIL'}] {c.get('name')}")
        for w in doc.get("warnings", []):
            print(f"  warning: {w}")
    if not doc.get("ok"):
        sys.exit(1)


def cmd_points(a):
    from .runtime import list_points, open_backend

    be, owned = open_backend(a.model, n_ctx=512, n_gpu_layers=0 if a.cpu else -1)
    try:
        doc = list_points(be.info)
    finally:
        if owned:
            be.close()
    _emit_doc(doc, a.out, as_json=a.json)
    if not a.json:
        print(f"{be.info.name} (arch={be.info.arch}, supported={doc['supported']}, L={be.info.n_layer}, D={be.info.n_embd})")
        for p in doc["points"]:
            tag = " [optional]" if p.get("optional") else ""
            print(f"  {p['name']:14s} shape={p['shape_last']}{tag}")
        for w in doc.get("warnings", []):
            print(f"  warning: {w}")


def cmd_capture(a):
    from .runtime import capture, estimate_capture_bytes, load_prompts_file, open_backend

    pts = tuple(x.strip() for x in a.points.split(",") if x.strip())
    label_cols = [x.strip() for x in a.label.split(",") if x.strip()] if a.label else None
    rows = load_prompts_file(
        a.prompts,
        text_col=a.text,
        label_cols=label_cols,
        group_col=a.group,
        id_col=a.id_col,
        pair_col=a.pair,
        context_col=a.context,
    )

    def _print_estimate(info) -> None:
        est = estimate_capture_bytes(len(rows), info, points=pts, at=a.at, dtype=a.dtype)
        print(f"capture estimate: {len(rows)} records, points={list(pts)}, at={a.at}, ~{est['total_mib']:.2f} MiB")
        if est.get("warning"):
            print(f"  warning: {est['warning']}")

    if a.dry_run and str(a.model).lower() != "mock":
        # Sizes come from the GGUF header: --dry-run does not load the model.
        from .runtime.llama_py import read_gguf_shape

        _print_estimate(read_gguf_shape(a.model))
        return
    srv = None if a.dry_run else _server_for(a)
    if srv is not None:
        out = Path(a.out).expanduser().resolve()
        runs_dir = srv.runs_dir.resolve() if srv.runs_dir is not None else None
        if runs_dir is None or out.parent != runs_dir:
            raise SystemExit(
                f"error: umbra serve at {srv.url} holds the model and writes runs into {runs_dir}; "
                f"--out {a.out} is outside it. Use --out {runs_dir / out.name if runs_dir else '<runs>/' + out.name}, "
                "or --no-server to load the model in this process (a second copy of it)."
            )
        summary = srv.remote().run_capture(
            out_name=out.name,
            prompts_path=str(Path(a.prompts).resolve()),
            model=a.model,
            points=list(pts),
            at=a.at,
            text_col=a.text,
            label_col=label_cols,
            group_col=a.group,
            id_col=a.id_col,
            pair_col=a.pair,
            context_col=a.context,
            capture_method=a.method,
            dtype=a.dtype,
            save_tokens=not a.no_tokens,
            resume=not a.no_resume,
            overwrite=a.overwrite,
            allow_untested=a.allow_untested,
            budget_gib=a.budget_gib,
            n_ctx=a.n_ctx,
            n_gpu_layers=0 if a.cpu else -1,
            flash_attn=a.flash_attn,
        )
        n_rec = (summary or {}).get("n_records")
        print(f"wrote {out}: {n_rec} records, points={(summary or {}).get('points')}")
        for w in (summary or {}).get("warnings") or []:
            print(f"  warning: {w}")
        return
    be, owned = open_backend(a.model, n_ctx=a.n_ctx, n_gpu_layers=0 if a.cpu else -1, flash_attn=a.flash_attn)
    try:
        _print_estimate(be.info)
        if a.dry_run:
            return
        run = capture(
            be,
            rows,
            out_dir=a.out,
            points=pts,
            at=a.at,
            capture_method=a.method,
            save_tokens=not a.no_tokens,
            dtype=a.dtype,
            resume=not a.no_resume,
            overwrite=a.overwrite,
            allow_untested=a.allow_untested,
            budget_gib=a.budget_gib,
        )
    finally:
        if owned:
            be.close()
    print(f"wrote {a.out}: {len(run)} records, points={run.manifest.points}")
    for w in run.manifest.warnings:
        print(f"  warning: {w}")


def cmd_lens(a):
    from .runtime import open_backend
    from .view import lens

    srv = _server_for(a)
    if srv is not None:
        doc = srv.remote().run_lens(prompt=a.prompt, token_index=a.token, top_k=a.top_k, seed=a.seed, model=a.model)
    else:
        be, owned = open_backend(a.model, n_ctx=a.n_ctx, n_gpu_layers=0 if a.cpu else -1)
        try:
            doc = lens(be, a.prompt, token_index=a.token, top_k=a.top_k, seed=a.seed)
        finally:
            if owned:
                be.close()
    _emit_doc(doc, a.out, as_json=a.json)
    if not a.json:
        print(f"lens token[{doc['token_index']}]={doc['token_text']!r} (final_top1_matches_logits={doc.get('final_top1_matches_logits')})")
        for layer in doc["layers"]:
            t0 = layer["top"][0] if layer["top"] else {}
            mark = "*" if layer.get("above_noise") else " "
            print(f"  L{layer['layer']:02d} {mark} {t0.get('token', '')!r:14s} p={t0.get('prob', 0.0):.3f} (noise={layer.get('noise_top1_prob', 0.0):.3f})")


def cmd_kv(a):
    from .runtime import open_backend
    from .view import kv_summary

    srv = _server_for(a)
    if srv is not None:
        doc = srv.remote().run_kv(prompt=a.prompt, model=a.model)
    else:
        be, owned = open_backend(a.model, n_ctx=a.n_ctx, n_gpu_layers=0 if a.cpu else -1)
        try:
            doc = kv_summary(be, a.prompt)
        finally:
            if owned:
                be.close()
    _emit_doc(doc, a.out, as_json=a.json)
    if not a.json:
        first = doc.get("first_token_norm_ratio") or doc.get("attention_sinks") or {}
        print(
            f"kv: {doc['n_tokens']} tokens, cache={doc['cache_bytes']:,} B ({doc['bytes_per_token']:,} B/tok), "
            f"first-token norm ratio K={first.get('k_ratio')} V={first.get('v_ratio')}"
        )


def cmd_contrast(a):
    from .measure.contrast import contrast
    from .runtime import open_backend

    suffix = _text_or_file(a.suffix) if a.suffix else ""
    if a.transplant and not suffix:
        raise SystemExit("error: --transplant requires a non-empty --suffix")

    pts = tuple(x.strip() for x in a.points.split(",") if x.strip())
    srv = _server_for(a)
    if srv is not None:
        doc = srv.remote().run_contrast(
            text=_text_or_file(a.text),
            context_a=_text_or_file(a.context_a),
            context_b=_text_or_file(a.context_b),
            suffix=suffix,
            transplant=a.transplant,
            points=list(pts),
            noise_floor=a.noise_floor,
            seed=a.seed,
            model=a.model,
        )
        _emit_doc(doc, a.out, as_json=a.json)
        if not a.json:
            print("  " + str(doc.get("verdict") or "contrast complete"))
        return
    be, owned = open_backend(a.model, n_ctx=a.n_ctx, n_gpu_layers=0 if a.cpu else -1, flash_attn=a.flash_attn)
    try:
        doc = contrast(
            be,
            _text_or_file(a.text),
            _text_or_file(a.context_a),
            _text_or_file(a.context_b),
            suffix=suffix,
            transplant=a.transplant,
            points=pts,
            noise_floor=a.noise_floor,
            seed=a.seed,
        )
    finally:
        if owned:
            be.close()
    _emit_doc(doc, a.out, as_json=a.json)
    if not a.json:
        print("  " + str(doc.get("verdict") or "contrast complete"))


def _resolve_cli_probe(probe_arg: str, **kw):
    from .measure.steer import resolve_probe

    return resolve_probe(probe_arg, **kw)


def cmd_steer(a):
    from .measure.steer import steer
    from .runtime import open_backend

    strengths = [float(x) for x in a.strength.split(",") if x.strip()]
    prompts = _prompts_from_arg(a.prompts)
    neutral = _prompts_from_arg(a.neutral) if a.neutral else None
    srv = _server_for(a)
    if srv is not None:
        doc = srv.remote().run_steer(
            cvec_path=a.cvec,
            prompts=prompts,
            neutral_prompts=neutral,
            strengths=strengths,
            max_tokens=a.max_tokens,
            temperature=a.temperature,
            layer_start=a.layer_start,
            layer_end=a.layer_end,
            seed=a.seed,
            model=a.model,
            probe=a.probe,
            probe_label=a.probe_label,
            probe_point=a.probe_point,
            probe_layer=a.probe_layer,
            probe_read_layer=a.probe_read_layer,
        )
        _print_steer(doc, a)
        return
    be, owned = open_backend(a.model, n_ctx=a.n_ctx, n_gpu_layers=0 if a.cpu else -1)
    try:
        probe_reader = None
        probe_layer = a.probe_layer
        if a.probe:
            probe_reader, probe_layer = _resolve_cli_probe(
                a.probe,
                probe_label=a.probe_label,
                probe_point=a.probe_point,
                probe_layer=a.probe_layer,
                n_layer=be.info.n_layer,
                n_embd=be.info.n_embd,
            )
        doc = steer(
            be,
            a.cvec,
            prompts,
            neutral_prompts=neutral,
            strengths=strengths,
            max_tokens=a.max_tokens,
            temperature=a.temperature,
            layer_start=a.layer_start,
            layer_end=a.layer_end,
            probe_reader=probe_reader,
            probe_layer=probe_layer,
            probe_read_layer=a.probe_read_layer,
            seed=a.seed,
        )
    finally:
        if owned:
            be.close()
    _print_steer(doc, a)


def _print_steer(doc, a):
    _emit_doc(doc, a.out, as_json=a.json)
    if not a.json:
        print("  " + str(doc.get("verdict") or "steer complete"))
        cv = doc.get("cvec") or {}
        if cv.get("steered_into"):
            print(f"  directions measured at layers {cv.get('steered_layers')} are added to l_out-{cv.get('steered_into')}")
        if doc.get("probe_read_layer") is not None:
            print(f"  probe fitted at layer {doc.get('probe_layer')}, read at layer {doc.get('probe_read_layer')}")
        for w in doc.get("warnings") or []:
            print(f"  warning: {w}")
        for row in doc.get("by_strength", []):
            se = row.get("side_effects") or {}
            t_kl = row.get("target_mean_kl")
            n_kl = se.get("mean_kl_from_base")
            p_shift = row.get("target_mean_probe_shift")
            t_chg = row.get("target_text_change_rate")
            probe_txt = f", probe_shift={p_shift:+.4f}" if p_shift is not None else ""
            print(
                f"  s={row['strength']:g}: target_text_chg={t_chg if t_chg is not None else 0.0:.2f}"
                f"{probe_txt}, target_kl={t_kl if t_kl is not None else float('nan'):.4f}, "
                f"neutral_kl={n_kl if n_kl is not None else float('nan'):.4f} ({row.get('side_effect_level')})"
            )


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


def _open_browser_soon(url: str) -> None:
    import threading
    import time
    import webbrowser

    def _go():
        time.sleep(0.4)
        webbrowser.open(url)

    threading.Thread(target=_go, daemon=True).start()


def cmd_serve(a):
    if getattr(a, "legacy", False):
        from .server import main as legacy_serve_main

        return legacy_serve_main(a.runs, a.host, a.port)
    from .serve.http import serve_main

    try:
        return serve_main(
            a.runs,
            a.host,
            a.port,
            demo=bool(getattr(a, "demo", False)),
            model=getattr(a, "model", None),
            max_session_mib=getattr(a, "session_cache_mib", None),
        )
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None


def _ui_note() -> str | None:
    from .serve.http import static_ui_built

    if static_ui_built():
        return None
    return (
        "note: the web UI is not built, so the page is a placeholder that lists the API, with no interface "
        "and no tour. Build it with: cd umbra-website && npm install && npm run build:lab"
    )


def cmd_open(a):
    from .serve.http import check_bind_host, make_server, run_server

    try:
        warning = check_bind_host(a.host)
        srv = make_server(a.runs, a.host, a.port, demo=False, model=a.model, max_session_mib=a.session_cache_mib)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    if warning:
        print(warning)
    note = _ui_note()
    if note:
        print(note)
    shown = f"[{a.host}]" if ":" in a.host else a.host
    if not a.no_browser:
        _open_browser_soon(f"http://{shown}:{srv.server_address[1]}/")
    run_server(srv, a.host, banner="umbra open", url_suffix="")
    return 0


def cmd_demo(a):
    import tempfile

    from .serve.http import check_bind_host, make_server, run_server

    try:
        check_bind_host(a.host)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    with tempfile.TemporaryDirectory(prefix="umbra-demo-") as td:
        # The synthetic run goes into a temporary folder, never into a folder of the user's.
        srv = make_server(td, a.host, a.port, demo=True, seed_demo_run=True)
        note = _ui_note()
        if note:
            print(note)
            print("umbra demo: serving the API in demo mode with one synthetic run (demo_synthetic)")
        else:
            print("umbra demo: the guided tour on the bundled demo pack (no model, no GPU)")
        shown = f"[{a.host}]" if ":" in a.host else a.host
        if not a.no_browser:
            _open_browser_soon(f"http://{shown}:{srv.server_address[1]}/?demo=1")
        run_server(srv, a.host, banner="umbra demo", url_suffix="?demo=1")
    return 0


def cmd_mcp(a):
    if getattr(a, "legacy", False):
        from .mcp import main as legacy_mcp_main

        return legacy_mcp_main(a.runs)
    from .serve.mcp import main as mcp_main

    return mcp_main(a.runs, model=getattr(a, "model", None), use_server=not getattr(a, "no_server", False))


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

    # ---- v2 runtime commands (Track B) ----
    p = sub.add_parser("doctor", help="run 6 capture/KV/lens self-checks and measure batch-shape noise floor")
    p.add_argument("model", help="GGUF model path or 'mock'")
    p.add_argument("--n-ctx", type=int, default=2048)
    p.add_argument("--cpu", action="store_true", help="force CPU (n_gpu_layers=0)")
    p.add_argument("--flash-attn", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="optional JSON (+HTML) output path")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("points", help="list available capture points for a model")
    p.add_argument("model", help="GGUF model path or 'mock'")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_points)

    p = sub.add_parser("capture", help="capture activations/KV from a GGUF model into a Format v2 Run")
    p.add_argument("model", help="GGUF model path or 'mock'")
    p.add_argument("--prompts", required=True, help="CSV, JSONL, or TXT file of prompts")
    p.add_argument("--out", required=True, help="output Run directory")
    p.add_argument("--points", default="resid", help="comma-separated points (e.g. resid,v,logits)")
    p.add_argument("--at", choices=("last", "mean", "all"), default="last")
    p.add_argument("--text", default="text", help="text column name in CSV/JSONL")
    p.add_argument("--label", help="comma-separated label column names")
    p.add_argument("--group", help="group column name")
    p.add_argument("--id-col", help="record id column name")
    p.add_argument("--pair", help="pair_id column name")
    p.add_argument("--context", help="context_id column name")
    p.add_argument("--method", choices=("cb_eval", "layer_inp"), default="cb_eval")
    p.add_argument("--dtype", choices=("float16", "float32"), default="float16")
    p.add_argument("--n-ctx", type=int, default=4096)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--flash-attn", action="store_true")
    p.add_argument("--no-tokens", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="rebuild run directory even if dataset/settings changed")
    p.add_argument("--allow-untested", action="store_true", help="allow capture on unverified llama-cpp-python versions")
    p.add_argument("--dry-run", action="store_true", help="print disk estimate and exit (reads the GGUF header only)")
    p.add_argument("--budget-gib", type=float, default=6.5,
                   help="VRAM budget for GpuWatch (default 6.5 for an 8 GB laptop; e.g. 34 on a 40 GB A100)")
    p.set_defaults(fn=cmd_capture)

    p = sub.add_parser("lens", help="lazy logit lens across all layers for one token with noise control")
    p.add_argument("model", help="GGUF model path or 'mock'")
    p.add_argument("prompt")
    p.add_argument("--token", type=int, default=-1, help="token index (default: -1, last token)")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--n-ctx", type=int, default=2048)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_lens)

    p = sub.add_parser("kv", help="inspect per-layer/per-head KV norms and attention sinks")
    p.add_argument("model", help="GGUF model path or 'mock'")
    p.add_argument("prompt")
    p.add_argument("--n-ctx", type=int, default=2048)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_kv)

    p = sub.add_parser("contrast", help="compare identical tokens in two contexts with optional KV transplant")
    p.add_argument("model", help="GGUF model path or 'mock'")
    p.add_argument("--text", required=True, help="shared text string or file path")
    p.add_argument("--context-a", required=True, help="context A string or file path")
    p.add_argument("--context-b", required=True, help="context B string or file path")
    p.add_argument("--suffix", default="", help="suffix decoded after shared text (required for --transplant)")
    p.add_argument("--points", default="resid,k,v")
    p.add_argument("--transplant", action="store_true", help="also test KV cell transplant vs clean/noise/zero controls")
    p.add_argument("--noise-floor", type=float)
    p.add_argument("--n-ctx", type=int, default=2048)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--flash-attn", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_contrast)

    p = sub.add_parser("steer", help="sweep control vector steering strengths with neutral-prompt side-effect meter")
    p.add_argument("model", help="GGUF model path or 'mock'")
    p.add_argument("--cvec", required=True, help="path to .cvec.gguf file")
    p.add_argument("--prompts", required=True, help="prompt string or newline-separated prompt file")
    p.add_argument("--neutral", help="optional newline-separated neutral control prompt file")
    p.add_argument("--strength", default="0,1,2,4", help="comma-separated steering strengths")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--layer-start", type=int)
    p.add_argument("--layer-end", type=int)
    p.add_argument("--probe", help="optional pinned probe (saved Run dir, .cvec.gguf, or .npy vector)")
    p.add_argument("--probe-label", help="label name when --probe points to a saved Run dir")
    p.add_argument("--probe-point", help="tensor point when --probe points to a saved Run dir")
    p.add_argument("--probe-layer", type=int, help="0-based layer the pinned probe was fitted on")
    p.add_argument("--probe-read-layer", type=int,
                   help="0-based layer the probe is read at (default: probe layer + 1, where a direction "
                        "measured at the probe's layer is added)")
    p.add_argument("--n-ctx", type=int, default=2048)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_steer)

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

    p = sub.add_parser("open", help="launch the local Umbra web UI (optionally loading a GGUF model)")
    p.add_argument("model", nargs="?", help="optional GGUF model path or 'mock'")
    p.add_argument("--runs", default="runs", help="folder of runs (the workspace)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not auto-open browser tab")
    p.add_argument("--session-cache-mib", type=int, default=None,
                   help="RAM for the Inspector's token cache (default 512 MiB; ~184 KB per token on Qwen3-4B)")
    p.set_defaults(fn=cmd_open)

    p = sub.add_parser("demo", help="the guided tour of the web UI on its bundled demo pack (no model, no GPU)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not auto-open browser tab")
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("serve", help="the local HTTP + SSE service behind the app")
    p.add_argument("--runs", default="runs", help="folder of runs (the workspace)")
    p.add_argument("--model", help="optional GGUF model path or 'mock' to preload")
    p.add_argument("--demo", action="store_true", help="run in read-only demo mode")
    p.add_argument("--legacy", action="store_true", help="run the legacy v1 HTTP server (umbra.server)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--session-cache-mib", type=int, default=None,
                   help="RAM for the Inspector's token cache (default 512 MiB; ~184 KB per token on Qwen3-4B)")
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("mcp", help="Umbra v2 MCP server over stdio (14 tools)")
    p.add_argument("--runs", default="runs", help="folder of runs (the workspace)")
    p.add_argument("--model", help="optional GGUF model path or 'mock' to preload")
    p.add_argument("--legacy", action="store_true", help="run the legacy v1 MCP server (umbra.mcp)")
    p.add_argument("--no-server", action="store_true",
                   help="load the model in this process even when umbra serve is running")
    p.set_defaults(fn=cmd_mcp)

    for name in ("doctor", "capture", "lens", "kv", "contrast", "steer"):
        sub.choices[name].add_argument(
            "--no-server", action="store_true",
            help="load the model in this process even when umbra serve is running (a second copy of it)",
        )

    a = ap.parse_args(argv)
    from .serve.client import ServerError

    try:
        a.fn(a)
    except ServerError as exc:
        raise SystemExit(f"error: {exc}") from None
    return 0


if __name__ == "__main__":
    sys.exit(main())
