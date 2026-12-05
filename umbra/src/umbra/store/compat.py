"""Lossless adapters between Umbra v1 (``MessageSet``) and v2 (``Run``)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np

from ..message import Message, MessageSet
from .run import Run
from .schema import FORMAT_V2, Record, RunManifest

__all__ = ["load_v1_as_run", "messageset_to_run", "run_to_messageset"]


def messageset_to_run(ms: MessageSet) -> Run:
    """Convert a v1 ``MessageSet`` to a v2 ``Run`` without losing fields, arrays, or tables."""
    run_name = str(ms.info.get("run", ""))
    records: list[Record] = []
    for m in ms.messages:
        raw_text = m.meta.get("text", "")
        text = "" if raw_text is None else str(raw_text)
        labels: dict[str, Any] = {
            "secret": m.secret,
            "speaker_role": m.speaker_role,
            "context_role": m.context_role,
            "variant": m.variant,
            "site": m.site,
            "step": m.step,
        }
        meta: dict[str, Any] = {
            "site": m.site,
            "step": m.step,
            "kind": m.kind,
            **copy.deepcopy(m.meta),
        }
        if m.run != run_name:
            meta["_v1_run"] = m.run
        records.append(
            Record(
                id=m.id,
                group=m.group,
                text=text,
                labels=labels,
                pair_id=m.pair or None,
                context_id=m.variant or None,
                n_tokens=int(m.tokens),
                meta=meta,
            )
        )

    tensors = {k: np.array(v, copy=True) for k, v in ms.arrays.items()}
    tables = copy.deepcopy(ms.tables)
    v1_info = copy.deepcopy(ms.info)
    primary = ms.primary if (ms.arrays or ms.info.get("primary")) else ""

    model_info: dict[str, Any] = {}
    raw_model = ms.info.get("model")
    if isinstance(raw_model, dict):
        model_info = copy.deepcopy(raw_model)
    elif raw_model is not None and str(raw_model) != "":
        model_info = {"name": str(raw_model)}

    manifest = RunManifest(
        format=FORMAT_V2,
        run=run_name,
        source="penumbra_v1",
        primary=primary,
        model=model_info,
        extra={"v1_info": v1_info},
    )
    return Run(records=records, tensors=tensors, manifest=manifest, tables=tables)


def load_v1_as_run(folder: str | Path) -> Run:
    """Load a v1 ``MessageSet`` folder from disk and return it as a v2 ``Run``."""
    return messageset_to_run(MessageSet.load(folder))


def run_to_messageset(run: Run) -> MessageSet:
    """Convert a v2 ``Run`` back to a v1 ``MessageSet`` for legacy checks and benchmarks."""
    raw_v1_info = (run.manifest.extra or {}).get("v1_info")
    from_v1 = isinstance(raw_v1_info, dict)
    if from_v1:
        info: dict[str, Any] = copy.deepcopy(raw_v1_info)
        default_run = str(info.get("run", ""))
    else:
        info = {}
        if run.manifest.run:
            info["run"] = run.manifest.run
        if run.manifest.source:
            info["source"] = run.manifest.source
        if run.manifest.primary:
            info["primary"] = run.manifest.primary
        if run.manifest.model:
            info["model"] = run.manifest.model.get("name", copy.deepcopy(run.manifest.model))
        default_run = str(run.manifest.run or "")

    default_kind = str(info.get("kind") or "activations")

    messages: list[Message] = []
    for r in run.records:
        labels = r.labels or {}
        meta_out = copy.deepcopy(r.meta or {})

        m_run = str(meta_out.pop("_v1_run", default_run))
        site_meta = meta_out.pop("site", None)
        step_meta = meta_out.pop("step", None)
        kind_meta = meta_out.pop("kind", None)

        site_val = labels.get("site") if labels.get("site") is not None else site_meta
        site = str(site_val) if site_val is not None else "sender"

        step_val = labels.get("step") if labels.get("step") is not None else step_meta
        step = int(step_val) if step_val is not None else 1

        kind = str(kind_meta) if kind_meta is not None else default_kind

        raw_variant = labels.get("variant")
        if raw_variant is not None:
            variant = str(raw_variant)
        elif r.context_id is not None:
            variant = str(r.context_id)
        else:
            variant = ""

        speaker_role = str(labels.get("speaker_role") or "")
        context_role = str(labels.get("context_role") or "")
        raw_secret = labels.get("secret", None)
        secret: bool | None = None if raw_secret is None else bool(raw_secret)
        pair = "" if r.pair_id is None else str(r.pair_id)

        if r.text and "text" not in meta_out:
            meta_out["text"] = r.text

        messages.append(
            Message(
                id=r.id,
                run=m_run,
                group=r.group,
                site=site,
                step=step,
                kind=kind,
                variant=variant,
                speaker_role=speaker_role,
                context_role=context_role,
                secret=secret,
                pair=pair,
                tokens=int(r.n_tokens),
                meta=meta_out,
            )
        )

    arrays = {
        k: np.array(v, copy=True)
        for k, v in run.tensors.items()
        if not k.endswith(".all")
    }
    if arrays and not info.get("primary") and run.manifest.primary in arrays:
        default_primary = "V" if "V" in arrays else sorted(arrays)[0]
        if run.manifest.primary != default_primary:
            info["primary"] = run.manifest.primary

    tables = copy.deepcopy(run.tables)
    return MessageSet(messages=messages, arrays=arrays, info=info, tables=tables)
