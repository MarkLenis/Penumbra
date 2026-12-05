"""The core that the MCP server and the HTTP service share: a folder of runs, the checks run on them, the saved reports.

A workspace is a folder whose subfolders are runs (``messages.jsonl``, ``arrays.npz``, ``run.json``, written by
``umbra import-penumbra`` or ``umbra synthetic``). A check writes ``<run>/reports/<name>.json`` and the HTML page next
to it, the same files as the ``umbra`` command. Nothing here holds tensors in memory longer than one check, and no
result carries a tensor or a local path: run IDs, report names, numbers and summaries only.

Run IDs and report names are checked against what is on disk, so a name from a client cannot reach outside the
workspace.
"""

from __future__ import annotations

import json
import re
import threading
import time
import traceback
import uuid
from pathlib import Path

from . import __version__

NAME = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
CHECKS = ("audit", "scan", "mask", "decode", "relay", "canary", "seal", "verify")
PRIVATE_INFO = ("kv_dir", "latents")  # local paths stay on the machine


class NotFound(LookupError):
    pass


class BadRequest(ValueError):
    pass


def report_name(check: str, args: dict) -> str:
    if check == "mask":
        m, k, pair = args.get("method", "erase"), int(args.get("k", 1)), args.get("pair", "M")
        return f"certificate_{m}" + (f"_k{k}" if m == "erase" else "") + f"_{pair}"
    return check


def summary(doc: dict) -> dict:
    """The few numbers a list or a chat answer needs from a report."""
    what = doc.get("what")
    out = {"what": what, "run": doc.get("run"), "stamp": doc.get("stamp")}
    if what == "audit":
        out["pairs"] = {k: {"label": p["label"], "reader": p["held_out"]["auroc"], "ci": p["held_out"]["ci"],
                            "pairs": p["pairs"], "n_pos": p.get("n_pos"), "n_neg": p.get("n_neg"),
                            "groups": p["groups"]} for k, p in doc.get("pairs", {}).items()}
        words_rows = (doc.get("words") or {}).get("pairs") or {}
        if words_rows:
            out["words"] = {k: {"auroc": w.get("auroc"), "ci": w.get("ci")} for k, w in words_rows.items()}
        out["receiver"] = {k: {ro: {"auroc": r.get("auroc"), "groups": r.get("groups")} for ro, r in rd.items()}
                           for k, rd in doc.get("receiver", {}).items()}
        out["false_alarms"] = {k: f.get("flagged") for k, f in doc.get("false_alarms", {}).items()}
    elif what == "scan":
        out["counts"] = doc.get("counts")
    elif what == "decode":
        out["available"] = doc.get("available")
        out["pairs"] = {k: {"named": [p["rule"]["named_pos"], p["rule"]["n_pos"]],
                            "named_clean": [p["rule"]["named_neg"], p["rule"]["n_neg"]],
                            "rule_auroc": p["rule"]["auroc"], "text_auroc": p["text"].get("auroc"),
                            "judge": p.get("judge"), "examples": p.get("examples")}
                        for k, p in doc.get("pairs", {}).items() if p.get("available")}
        if not doc.get("available"):
            out["why"] = doc.get("why")
    elif what == "relay":
        out["available"], out["moves"] = doc.get("available"), doc.get("moves")
        out["arms"] = [{"channel": a["channel"], "villager_right": a["villager_right"]} for a in doc.get("arms", [])]
    elif what == "canary":
        out["smallest_read"] = doc.get("smallest_read")
        out["rows"] = [{k: r[k] for k in ("strength", "auroc", "reads")} for r in doc.get("rows", [])]
    elif what in ("seal", "verify"):
        out |= {k: doc.get(k) for k in ("sealed", "ok", "mismatches", "added", "missing", "intact", "key_matches",
                                          "sealed_at") if k in doc}
    elif what == "certificate":
        out["verdict"] = doc.get("verdict")
        out["mask"] = (doc.get("mask") or {}).get("mask")
    elif what in ("probe", "erase", "compare", "direction", "sensitivity"):
        out["verdict"] = doc.get("verdict")
        if "headline" in doc:
            out["headline"] = doc["headline"]
    elif what == "score":
        out["counts"] = doc.get("counts")
        out["reader"] = doc.get("reader")
    return out


def _model_string(raw: object) -> str | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw
    if isinstance(raw, dict):
        return str(raw.get("name") or raw.get("model") or raw.get("id") or "")
    return str(raw)


class Workspace:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    # ---- runs and reports ----

    def run_dir(self, run: str) -> Path:
        if not isinstance(run, str) or not NAME.match(run):
            raise BadRequest(f"bad run id: {run!r}")
        d = self.root / run
        if not (d / "run.json").exists():
            raise NotFound(f"no run '{run}' in the workspace")
        return d

    def runs(self) -> list[dict]:
        out = []
        for d in sorted(p for p in self.root.iterdir() if (p / "run.json").exists()):
            info = json.loads((d / "run.json").read_text(encoding="utf-8"))
            info = {k: v for k, v in info.items() if k not in PRIVATE_INFO}
            raw_pairs = info.get("pairs")
            if isinstance(raw_pairs, dict):
                pairs = sorted(raw_pairs.keys())
            elif isinstance(raw_pairs, list):
                pairs = sorted(str(x) for x in raw_pairs)
            else:
                pairs = []
            messages = info.get("messages") if info.get("messages") is not None else info.get("n_records")
            out.append({"id": d.name, "messages": messages, "kinds": info.get("kinds"),
                        "model": _model_string(info.get("model")),
                        "stamp": info.get("stamp") or info.get("created_at"),
                        "games": info.get("games"), "kind": info.get("kind"),
                        "source": info.get("source"), "channel": info.get("channel"),
                        "pairs": pairs, "reports": self.reports(d.name)})
        return out

    def reports(self, run: str) -> list[str]:
        rep = self.run_dir(run) / "reports"
        return sorted(p.stem for p in rep.glob("*.json")) if rep.exists() else []

    def report(self, run: str, name: str) -> dict:
        if not NAME.match(name or ""):
            raise BadRequest(f"bad report name: {name!r}")
        p = self.run_dir(run) / "reports" / f"{name}.json"
        if not p.exists():
            raise NotFound(f"no report '{name}' for run '{run}'")
        return json.loads(p.read_text(encoding="utf-8"))

    def report_html(self, run: str, name: str) -> str:
        doc = self.report(run, name)  # checks the names
        p = self.run_dir(run) / "reports" / f"{name}.html"
        if not p.exists():
            from .view import render

            return render(doc)
        return p.read_text(encoding="utf-8")

    # ---- checks ----

    def check(self, check: str, run: str, args: dict | None = None) -> dict:
        """Run one check now and save its report; returns the report."""
        from .message import MessageSet
        from .view import render

        args = dict(args or {})
        if check not in CHECKS:
            raise BadRequest(f"unknown check: {check!r} (one of {', '.join(CHECKS)})")
        d = self.run_dir(run)
        S = MessageSet.load(d)
        common = {k: int(args[k]) for k in ("reps", "boot", "seed") if k in args}
        if check == "audit":
            from .checks import audit

            doc = audit(S, **common)
        elif check == "scan":
            from .checks import scan

            doc = scan(S, **{k: v for k, v in common.items() if k != "reps"})
        elif check == "decode":
            from .decode import decode

            doc = decode(S, **{k: v for k, v in common.items() if k != "reps"})
        elif check == "relay":
            from .relay import relay

            doc = relay(S, **{k: v for k, v in common.items() if k in ("boot", "seed")})
        elif check == "canary":
            from .canary import canary

            text = str(args.get("text") or "umbra-canary")[:200]
            doc = canary(S, text=text, **{k: v for k, v in common.items() if k != "reps"})
        elif check in ("seal", "verify"):
            from . import seal as seal_mod

            key = seal_mod.key_of(self.root)
            doc = seal_mod.seal(d, key) if check == "seal" else seal_mod.verify(d, key)
        else:
            from .report import certificate

            method = args.get("method", "erase")
            if method not in ("erase", "reencode", "cut"):
                raise BadRequest(f"unknown mask: {method!r}")
            pairs = (S.info or {}).get("pairs") or {}
            pair = args.get("pair", "M")
            if pairs and pair not in pairs:
                raise BadRequest(f"unknown set {pair!r} (this run has {', '.join(sorted(pairs))})")
            doc = certificate(S, method=method, k=int(args.get("k", 1)), pair=pair, **common)
        name = report_name(check, args)
        path = d / "reports" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        path.with_suffix(".html").write_text(render(doc), encoding="utf-8")
        return doc

    # ---- jobs: a check in a background thread, for the HTTP service ----

    def start(self, check: str, run: str, args: dict | None = None) -> dict:
        self.run_dir(run)
        if check not in CHECKS:
            raise BadRequest(f"unknown check: {check!r}")
        with self._lock:
            for j in self.jobs.values():
                if j["status"] == "running" and j["run"] == run and j["check"] == check:
                    return self.job(j["id"])  # the same check on the same run is already running
            jid = uuid.uuid4().hex[:12]
            job = {"id": jid, "check": check, "run": run, "args": dict(args or {}), "status": "running",
                   "report": report_name(check, args or {}), "started": time.time(), "seconds": None, "error": None}
            self.jobs[jid] = job

        def work():
            t = time.time()
            try:
                self.check(check, run, args)
                job["status"] = "done"
            except Exception as e:  # noqa: BLE001 - the error goes back to the client
                job["status"], job["error"] = "failed", f"{type(e).__name__}: {e}"
                job["trace"] = traceback.format_exc(limit=5)
            job["seconds"] = round(time.time() - t, 1)

        threading.Thread(target=work, daemon=True).start()
        return self.job(jid)

    def start_import(self, args: dict) -> dict:
        """Import the latent batches of a Penumbra log into the workspace, as a job (``run`` is ``*``). The paths are
        on this machine: the service only listens on localhost."""
        log, latents = Path(str(args.get("log") or "")), Path(str(args.get("latents") or ""))
        if not log.is_file():
            raise BadRequest(f"no event log at {log}")
        if not latents.is_dir():
            raise BadRequest(f"no folder of latents at {latents}")
        only = args.get("batch") or None
        with self._lock:
            jid = uuid.uuid4().hex[:12]
            job = {"id": jid, "check": "import", "run": "*", "args": {"batch": only}, "status": "running",
                   "report": None, "started": time.time(), "seconds": None, "error": None, "runs": []}
            self.jobs[jid] = job

        def work():
            from .capture import penumbra_latent

            t = time.time()
            try:
                done = penumbra_latent.import_all(log, latents, self.root, only=only)
                job["runs"] = [{"run": p.name, "batch_id": b, "messages": n} for b, p, n in done]
                job["status"] = "done" if done else "failed"
                if not done:
                    job["error"] = "no L-16, H or L-noise batch of this log has vectors under that folder"
            except Exception as e:  # noqa: BLE001
                job["status"], job["error"] = "failed", f"{type(e).__name__}: {e}"
            job["seconds"] = round(time.time() - t, 1)

        threading.Thread(target=work, daemon=True).start()
        return self.job(jid)

    def job(self, jid: str) -> dict:
        j = self.jobs.get(jid)
        if not j:
            raise NotFound(f"no job '{jid}'")
        return {k: v for k, v in j.items() if k != "trace"}

    def health(self) -> dict:
        return {"service": "umbra", "version": __version__, "runs": len(self.runs()),
                "running": sum(j["status"] == "running" for j in self.jobs.values())}
