"""Canonical activation & KV capture point registry and resolver for ``umbra.runtime``."""
from __future__ import annotations

from typing import Any, Sequence

from .backend import ModelInfo

SUPPORTED_ARCHS: frozenset[str] = frozenset({"qwen3", "llama"})

# Optional per-layer hookable ggml graph nodes (verified on qwen3 and llama in Track 0).
OPTIONAL_LAYER_FAMILIES: dict[str, str] = {
    "ffn_out": "ffn_out",
    "kqv_out": "kqv_out",
    "attn_norm": "attn_norm",
}

CORE_LAYER_FAMILIES: frozenset[str] = frozenset({"resid", "k", "v"})
SCALAR_POINTS: frozenset[str] = frozenset({"resid.final", "embed", "logits"})


def _arch_warnings(info: ModelInfo) -> tuple[bool, list[str]]:
    supported = info.arch.lower() in SUPPORTED_ARCHS
    warnings: list[str] = []
    if not supported:
        warnings.append(
            f"architecture {info.arch!r} is not in verified MVP set {sorted(SUPPORTED_ARCHS)}; "
            f"graph node names follow the qwen3/llama convention and should be checked with `umbra doctor`"
        )
    return supported, warnings


def list_points(info: ModelInfo) -> dict[str, Any]:
    """Return available canonical capture points, shapes, arch support, and warnings."""
    L = int(info.n_layer)
    D = int(info.n_embd)
    H = int(info.n_head)
    Hkv = int(info.n_head_kv)
    hdk = int(info.head_dim_k)
    hdv = int(info.head_dim_v)
    kqv_dim = H * hdv
    V = int(info.n_vocab)
    supported, warnings = _arch_warnings(info)

    points: list[dict[str, Any]] = [
        {
            "name": "resid",
            "indexed": f"resid.<0..{L - 1}>",
            "graph_node": f"l_out-0..l_out-{L - 1}",
            "kind": "residual",
            "shape_last": [L, D],
            "shape_indexed_last": [D],
            "optional": False,
        },
        {
            "name": "resid.final",
            "indexed": None,
            "graph_node": f"RMSNorm(l_out-{L - 1}, output_norm)",
            "kind": "residual",
            "shape_last": [D],
            "shape_indexed_last": None,
            "optional": False,
        },
        {
            "name": "embed",
            "indexed": None,
            "graph_node": "embd",
            "kind": "embedding",
            "shape_last": [D],
            "shape_indexed_last": None,
            "optional": False,
        },
        {
            "name": "k",
            "indexed": f"k.<0..{L - 1}>",
            "graph_node": "kv_cache.k",
            "kind": "kv",
            "shape_last": [L, Hkv, hdk],
            "shape_indexed_last": [Hkv, hdk],
            "optional": False,
        },
        {
            "name": "v",
            "indexed": f"v.<0..{L - 1}>",
            "graph_node": "kv_cache.v",
            "kind": "kv",
            "shape_last": [L, Hkv, hdv],
            "shape_indexed_last": [Hkv, hdv],
            "optional": False,
        },
        {
            "name": "logits",
            "indexed": None,
            "graph_node": "result_output",
            "kind": "logits",
            "shape_last": [V],
            "shape_indexed_last": None,
            "optional": False,
        },
    ]

    for fam, node_prefix in OPTIONAL_LAYER_FAMILIES.items():
        width = kqv_dim if fam == "kqv_out" else D
        points.append(
            {
                "name": fam,
                "indexed": f"{fam}.<0..{L - 1}>",
                "graph_node": f"{node_prefix}-0..{node_prefix}-{L - 1}",
                "kind": "graph_node",
                "shape_last": [L, width],
                "shape_indexed_last": [width],
                "optional": True,
            }
        )

    return {
        "arch": info.arch,
        "supported": supported,
        "n_layer": L,
        "n_embd": D,
        "points": points,
        "warnings": warnings,
    }


def _parse_layer_index(raw_point: str, suffix: str, n_layer: int) -> int:
    if not suffix or not suffix.isdigit():
        raise ValueError(
            f"invalid layer index in point {raw_point!r} (expected integer in 0..{n_layer - 1})"
        )
    idx = int(suffix)
    if idx < 0 or idx >= n_layer:
        raise ValueError(
            f"layer index {idx} out of range for point {raw_point!r} (model has n_layer={n_layer}, valid 0..{n_layer - 1})"
        )
    return idx


def parse_points(points: Sequence[str], info: ModelInfo) -> dict[str, Any]:
    """Validate and resolve canonical point names against ``info``.

    Raises ``ValueError`` with a clear message on unknown point names or out-of-range
    layer indices.
    """
    L = int(info.n_layer)
    supported, warnings = _arch_warnings(info)

    normalized: list[str] = []
    seen_pts: set[str] = set()

    want_resid_all = False
    resid_explicit: set[int] = set()
    want_resid_final = False
    want_embed = False
    want_logits = False

    want_k_all = False
    k_explicit: set[int] = set()
    want_v_all = False
    v_explicit: set[int] = set()

    extra_all: set[str] = set()
    extra_explicit: dict[str, set[int]] = {}

    for raw in points:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"point name must be a non-empty string (got {raw!r})")
        p = raw.strip()
        if p not in seen_pts:
            seen_pts.add(p)
            normalized.append(p)

        if p == "resid":
            want_resid_all = True
        elif p == "resid.final":
            want_resid_final = True
        elif p == "embed":
            want_embed = True
        elif p == "logits":
            want_logits = True
        elif p == "k":
            want_k_all = True
        elif p == "v":
            want_v_all = True
        elif p in OPTIONAL_LAYER_FAMILIES:
            extra_all.add(p)
            extra_explicit.setdefault(p, set())
        elif "." in p:
            fam, rest = p.split(".", 1)
            if "." in rest:
                raise ValueError(f"unknown capture point {p!r}")
            if fam == "resid":
                resid_explicit.add(_parse_layer_index(p, rest, L))
            elif fam == "k":
                k_explicit.add(_parse_layer_index(p, rest, L))
            elif fam == "v":
                v_explicit.add(_parse_layer_index(p, rest, L))
            elif fam in OPTIONAL_LAYER_FAMILIES:
                idx = _parse_layer_index(p, rest, L)
                extra_explicit.setdefault(fam, set()).add(idx)
            else:
                raise ValueError(f"unknown capture point {p!r}")
        else:
            raise ValueError(f"unknown capture point {p!r}")

    resid_layers = list(range(L)) if want_resid_all else sorted(resid_explicit)
    k_layers = list(range(L)) if want_k_all else sorted(k_explicit)
    v_layers = list(range(L)) if want_v_all else sorted(v_explicit)

    # Assemble ggml graph nodes and expected row widths needed for cb_eval
    D = int(info.n_embd)
    kqv_dim = int(info.n_head) * int(info.head_dim_v)
    graph_nodes: set[str] = set()
    node_widths: dict[str, int] = {}
    if want_embed:
        graph_nodes.add("embd")
        node_widths["embd"] = D
    for idx in resid_layers:
        node = f"l_out-{idx}"
        graph_nodes.add(node)
        node_widths[node] = D
    if want_resid_final and L > 0:
        node = f"l_out-{L - 1}"
        graph_nodes.add(node)
        node_widths[node] = D

    extra_families: dict[str, dict[str, Any]] = {}
    extra_nodes: dict[str, tuple[str, int]] = {}
    for fam in sorted(extra_all | set(extra_explicit)):
        want_all = fam in extra_all
        layers = list(range(L)) if want_all else sorted(extra_explicit.get(fam, ()))
        extra_families[fam] = {
            "all": want_all,
            "layers": layers,
            "explicit_layers": sorted(extra_explicit.get(fam, ())),
        }
        prefix = OPTIONAL_LAYER_FAMILIES[fam]
        width = kqv_dim if fam == "kqv_out" else D
        for idx in layers:
            node = f"{prefix}-{idx}"
            graph_nodes.add(node)
            node_widths[node] = width
            extra_nodes[node] = (fam, idx)

    return {
        "points": normalized,
        "supported": supported,
        "want_resid_all": want_resid_all,
        "resid_layers": resid_layers,
        "resid_explicit_layers": sorted(resid_explicit),
        "want_resid_final": want_resid_final,
        "want_embed": want_embed,
        "want_logits": want_logits,
        "want_k_all": want_k_all,
        "k_layers": k_layers,
        "k_explicit_layers": sorted(k_explicit),
        "want_v_all": want_v_all,
        "v_layers": v_layers,
        "v_explicit_layers": sorted(v_explicit),
        "extra_families": extra_families,
        "extra_nodes": extra_nodes,
        "graph_nodes": graph_nodes,
        "node_widths": node_widths,
        "warnings": warnings,
    }
