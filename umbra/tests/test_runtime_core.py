"""Fast CPU unit tests for Track B1 runtime core (no GPU or llama-cpp-python required)."""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from umbra.measure.direction import export_cvec_gguf
from umbra.runtime import Backend, MockBackend, ModelInfo
from umbra.runtime.cvec import apply_cvec, clear_cvec, load_cvec_array
from umbra.runtime.doctor import doctor
from umbra.runtime.gpu import GpuWatch, add_cuda_dll_dirs, gpu_info
from umbra.runtime.kvcells import (
    STATE_MAGIC_0337,
    kv_bytes_per_cell,
    pack_state_with_kv,
    parse_state,
    shift,
)
from umbra.runtime.points import list_points, parse_points


def _make_info(arch: str = "qwen3", n_layer: int = 4, n_embd: int = 32) -> ModelInfo:
    return ModelInfo(
        path=f"mock://{arch}",
        sha256="0" * 64,
        name=f"mock-{arch}",
        arch=arch,
        n_layer=n_layer,
        n_embd=n_embd,
        n_head=4,
        n_head_kv=2,
        head_dim_k=n_embd // 4,
        head_dim_v=n_embd // 4,
        n_vocab=256,
        rms_eps=1e-6,
        tied_embeddings=False,
        quant="mock",
        backend_name="mock",
        gpu_offload=False,
        flash_attn=False,
    )


def _encode_bf16(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    return (u32 >> np.uint32(16)).astype(np.uint16).tobytes()


def _build_synthetic_kv_blob(
    pos: list[int],
    k: np.ndarray,
    v: np.ndarray,
    *,
    fmt: str = "0.3.37",
    v_trans: bool = True,
    k_type: int = 1,
    v_type: int = 1,
    seq_id: int = 0,
) -> bytes:
    """Build a synthetic llama.cpp KV state blob matching either 0.3.16 or 0.3.37."""
    n_layer, n_cells, d_k = k.shape
    _, _, d_v = v.shape
    parts: list[bytes] = []
    if fmt == "0.3.37":
        parts.append(struct.pack("<2I", STATE_MAGIC_0337, seq_id))
    parts.append(struct.pack("<I", 1))  # n_stream = 1
    parts.append(struct.pack("<I", n_cells))
    for p in pos:
        parts.append(struct.pack("<iIi", int(p), 1, seq_id))
    parts.append(struct.pack("<2I", 1 if v_trans else 0, n_layer))
    if fmt == "0.3.37":
        parts.append(struct.pack("<2I", 0, 0))  # pad0, pad1

    def _enc(a: np.ndarray, gtype: int) -> tuple[bytes, int]:
        if gtype == 0:
            return np.ascontiguousarray(a, dtype=np.float32).tobytes(), 4
        if gtype == 1:
            return np.ascontiguousarray(a, dtype=np.float16).tobytes(), 2
        if gtype == 30:
            return _encode_bf16(a), 2
        # Quantized dummy payload for negative test
        return b"\x00" * (a.size), 1

    for l in range(n_layer):
        raw_k, el = _enc(k[l], k_type)
        parts.append(struct.pack("<iQ", k_type, d_k * el))
        parts.append(raw_k)

    for l in range(n_layer):
        parts.append(struct.pack("<i", v_type))
        if not v_trans:
            raw_v, el = _enc(v[l], v_type)
            parts.append(struct.pack("<Q", d_v * el))
            parts.append(raw_v)
        else:
            raw_vt, el = _enc(v[l].T, v_type)
            parts.append(struct.pack("<2I", el, d_v))
            parts.append(raw_vt)
    return b"".join(parts)


# ---------------------------------------------------------------------------
# doctor + MockBackend
# ---------------------------------------------------------------------------

def test_doctor_passes_all_6_checks_on_mock():
    backend = MockBackend(n_layer=4, n_embd=32, arch="qwen3", seed=0)
    assert isinstance(backend, Backend)
    rep = doctor(backend, seed=0)
    assert rep["kind"] == "doctor"
    assert rep["ok"] is True
    assert len(rep["checks"]) == 6
    names = [c["name"] for c in rep["checks"]]
    assert names == [
        "determinism_with_capture",
        "lens_matches_logits",
        "capture_paths_agree",
        "kv_layer0_context_invariance",
        "kv_save_restore_roundtrip",
        "batch_shape_noise_floor",
    ]
    for chk in rep["checks"]:
        assert chk["ok"] is True, f"check failed: {chk}"
    assert "noise_floor" in rep
    assert rep["noise_floor"]["argmax_3chunk"] is True
    assert rep["noise_floor"]["argmax_1by1"] is True
    assert rep["warnings"] == []
    # Must be JSON-serializable without custom encoders.
    encoded = json.dumps(rep)
    assert isinstance(encoded, str) and len(encoded) > 50


def test_doctor_accepts_mock_string_and_warns_on_untested_arch():
    rep_str = doctor("mock")
    assert rep_str["ok"] is True
    assert rep_str["status"] == "pass"
    assert rep_str["noise_floor"]["unit"] == "max_abs_diff_over_std"
    assert len(rep_str["checks"]) == 6

    untested = MockBackend(n_layer=4, n_embd=32, arch="gemma2", seed=1)
    rep_untested = doctor(untested)
    assert rep_untested["ok"] is True
    assert any("gemma2" in w for w in rep_untested["warnings"])

    # Non-mock backend with unverified llama_cpp_version reports status='not_checked'
    old_ver_info = ModelInfo(
        **{**untested.info.to_dict(), "backend_name": "llama_py", "llama_cpp_version": "0.3.16"}
    )

    class _OldVersionProxy(MockBackend):
        @property
        def info(self) -> ModelInfo:
            return old_ver_info

    rep_old = doctor(_OldVersionProxy(n_layer=4, n_embd=32, seed=1))
    assert rep_old["status"] == "not_checked"
    assert rep_old["version_verified"] is False
    assert any("0.3.16" in w for w in rep_old["warnings"])


# ---------------------------------------------------------------------------
# points registry & validation
# ---------------------------------------------------------------------------

def test_points_list_and_parse_supported_and_untested():
    q_info = _make_info("qwen3", n_layer=4, n_embd=64)
    l_info = _make_info("llama", n_layer=4, n_embd=64)
    g_info = _make_info("mistral_custom", n_layer=4, n_embd=64)

    ql = list_points(q_info)
    assert ql["supported"] is True
    assert ql["warnings"] == []
    assert any(p["name"] == "embed" and p["graph_node"] == "embd" for p in ql["points"])
    assert any(p["name"] == "ffn_out" and p["optional"] is True for p in ql["points"])

    assert list_points(l_info)["supported"] is True
    gl = list_points(g_info)
    assert gl["supported"] is False
    assert len(gl["warnings"]) == 1

    parsed = parse_points(
        ["resid", "resid.2", "resid.final", "embed", "k.0", "v", "logits", "ffn_out.1", "kqv_out", "attn_norm.3"],
        q_info,
    )
    assert parsed["want_resid_all"] is True
    assert parsed["resid_layers"] == [0, 1, 2, 3]
    assert parsed["resid_explicit_layers"] == [2]
    assert parsed["want_resid_final"] is True
    assert parsed["want_embed"] is True
    assert parsed["want_logits"] is True
    assert parsed["k_layers"] == [0]
    assert parsed["v_layers"] == [0, 1, 2, 3]
    assert "embd" in parsed["graph_nodes"]
    assert "l_out-3" in parsed["graph_nodes"]
    assert "ffn_out-1" in parsed["graph_nodes"]
    assert "kqv_out-0" in parsed["graph_nodes"]
    assert "attn_norm-3" in parsed["graph_nodes"]

    # kqv_out width uses n_head * head_dim_v (may differ from n_embd, e.g. Qwen3-4B)
    qwen4b_like = ModelInfo(
        path="mock://qwen4b-like",
        sha256="1" * 64,
        name="qwen4b-like",
        arch="qwen3",
        n_layer=4,
        n_embd=2560,
        n_head=32,
        n_head_kv=8,
        head_dim_k=128,
        head_dim_v=128,
        n_vocab=256,
        rms_eps=1e-6,
        tied_embeddings=True,
        quant="Q4_K_M",
        backend_name="mock",
        gpu_offload=False,
        flash_attn=False,
    )
    ql4 = list_points(qwen4b_like)
    kqv_entry = next(p for p in ql4["points"] if p["name"] == "kqv_out")
    assert kqv_entry["shape_last"] == [4, 4096]
    assert kqv_entry["shape_indexed_last"] == [4096]
    parsed4 = parse_points(["kqv_out.1"], qwen4b_like)
    assert parsed4["node_widths"]["kqv_out-1"] == 4096


@pytest.mark.parametrize(
    "bad_point",
    ["", "   ", "resid.4", "resid.-1", "resid.abc", "k.99", "v.4", "unknown", "ffn_out.4", "resid.0.1"],
)
def test_points_parse_rejects_invalid(bad_point: str):
    info = _make_info("qwen3", n_layer=4, n_embd=32)
    with pytest.raises(ValueError):
        parse_points([bad_point], info)


# ---------------------------------------------------------------------------
# cvec buffer packing & adapter calls
# ---------------------------------------------------------------------------

def test_cvec_load_from_gguf_mapping_and_array(tmp_path: Path):
    rng = np.random.default_rng(7)
    n_layer, n_embd = 5, 16
    dirs_0based = {l: rng.standard_normal(n_embd).astype(np.float32) for l in range(n_layer - 1)}

    # 1) .cvec.gguf (one_based=True -> direction.1..direction.4 -> buf[0..3])
    gguf_path = export_cvec_gguf(dirs_0based, tmp_path / "steer.cvec.gguf", arch="qwen3", one_based=True)
    buf, il_s, il_e = load_cvec_array(gguf_path, n_layer, n_embd, strength=2.5)
    assert buf.shape == (n_layer - 1, n_embd)
    assert buf.dtype == np.float32
    assert buf.flags["C_CONTIGUOUS"]
    assert (il_s, il_e) == (1, n_layer - 1)
    np.testing.assert_allclose(buf[0], dirs_0based[0] * 2.5, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(buf[3], dirs_0based[3] * 2.5, rtol=1e-6, atol=1e-6)

    # 2) Mapping (explicit one_based=False for 0-based keys; default one_based=True rejects key 0)
    with pytest.raises(ValueError, match="one_based=False"):
        load_cvec_array(dirs_0based, n_layer, n_embd, strength=1.0)
    buf_m0, s0, e0 = load_cvec_array(
        dirs_0based, n_layer, n_embd, strength=1.0, layer_start=2, layer_end=3, one_based=False
    )
    assert (s0, e0) == (2, 3)
    np.testing.assert_allclose(buf_m0[0], dirs_0based[0], rtol=1e-6)

    # 3) Mapping (explicit 1-based keys: {1: v1, 3: v3})
    v1 = rng.standard_normal(n_embd).astype(np.float32)
    v3 = rng.standard_normal(n_embd).astype(np.float32)
    buf_m1, _, _ = load_cvec_array({1: v1, 3: v3}, n_layer, n_embd, strength=0.5, one_based=True)
    np.testing.assert_allclose(buf_m1[0], v1 * 0.5, rtol=1e-6)
    np.testing.assert_allclose(buf_m1[1], np.zeros(n_embd, dtype=np.float32))
    np.testing.assert_allclose(buf_m1[2], v3 * 0.5, rtol=1e-6)

    # 4) 2D ndarray of both (n_layer - 1, n_embd) and (n_layer, n_embd) (warns when dropping non-zero last row)
    arr_lm1 = rng.standard_normal((n_layer - 1, n_embd)).astype(np.float32)
    buf_a1, _, _ = load_cvec_array(arr_lm1, n_layer, n_embd, strength=-1.0)
    np.testing.assert_allclose(buf_a1, -arr_lm1, rtol=1e-6)

    arr_l = rng.standard_normal((n_layer, n_embd)).astype(np.float32)
    with pytest.warns(UserWarning, match="last layer"):
        buf_a2, _, _ = load_cvec_array(arr_l, n_layer, n_embd, strength=1.0)
    np.testing.assert_allclose(buf_a2, arr_l[: n_layer - 1], rtol=1e-6)

    # MockBackend.set_cvec matches LlamaPyBackend (1-based il_start/il_end, row il-1 -> l_out-il)
    mb = MockBackend(n_layer=4, n_embd=16, seed=0)
    with pytest.warns(UserWarning, match="last layer"):
        mb.set_cvec({4: np.ones(16, dtype=np.float32)}, strength=2.0, one_based=True)
    assert mb._cvec == {}
    mb.set_cvec({1: np.ones(16, dtype=np.float32)}, strength=2.0, layer_start=1, layer_end=1, one_based=True)
    # buf[il - 1] is added to the output of block il (l_out-il), as in llama.cpp
    assert list(mb._cvec.keys()) == [1]

    with pytest.raises(ValueError):
        load_cvec_array(np.zeros((2, n_embd), dtype=np.float32), n_layer, n_embd)
    with pytest.raises(ValueError):
        load_cvec_array(arr_lm1, n_layer, n_embd, layer_start=3, layer_end=2)


def test_cvec_apply_and_clear_calls():
    calls: list[tuple[Any, ...]] = []

    class FakeL:
        def llama_set_adapter_cvec(self, ctx, ptr, n_floats, n_embd, il_s, il_e):
            calls.append((ctx, ptr, n_floats, n_embd, il_s, il_e))
            return 0

    buf = np.ones((3, 8), dtype=np.float32)
    assert apply_cvec(FakeL(), "CTX", buf, 8, 1, 3) == 0
    assert clear_cvec(FakeL(), "CTX", 8) == 0
    assert calls[0][0] == "CTX" and calls[0][2:] == (24, 8, 1, 3)
    assert calls[1] == ("CTX", None, 0, 8, -1, -1)


# ---------------------------------------------------------------------------
# kvcells synthetic 0.3.16 & 0.3.37 parsing + pack_state_with_kv
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", ["0.3.16", "0.3.37"])
@pytest.mark.parametrize("v_trans", [False, True])
@pytest.mark.parametrize("dtype_code", [0, 1, 30])
def test_kvcells_parse_and_pack_roundtrip(fmt: str, v_trans: bool, dtype_code: int):
    rng = np.random.default_rng(123)
    n_layer, n_cells, d_k, d_v = 3, 5, 16, 16
    # Intentionally unsorted physical cell positions to verify sorting & inverse permutation
    phys_pos = [4, 1, 3, 0, 2]
    k_phys = rng.standard_normal((n_layer, n_cells, d_k)).astype(np.float32)
    v_phys = rng.standard_normal((n_layer, n_cells, d_v)).astype(np.float32)

    blob = _build_synthetic_kv_blob(
        phys_pos, k_phys, v_phys, fmt=fmt, v_trans=v_trans, k_type=dtype_code, v_type=dtype_code, seq_id=2
    )
    parsed = parse_state(blob)
    assert parsed["format"] == fmt
    assert parsed["v_trans"] is v_trans
    assert parsed["k_type"] == dtype_code
    assert parsed["v_type"] == dtype_code
    assert parsed["seq_id"] == (2 if fmt == "0.3.37" else None)
    np.testing.assert_array_equal(parsed["pos"], np.array([0, 1, 2, 3, 4], dtype=np.int64))

    order = np.argsort(phys_pos, kind="stable")
    tol = 1e-6 if dtype_code == 0 else (2e-3 if dtype_code == 1 else 2e-2)
    np.testing.assert_allclose(parsed["k"], k_phys[:, order], atol=tol, rtol=tol)
    np.testing.assert_allclose(parsed["v"], v_phys[:, order], atol=tol, rtol=tol)

    # Overwrite K/V with zeros and with new random values via pack_state_with_kv
    k_new = np.zeros_like(parsed["k"])
    v_new = rng.standard_normal(parsed["v"].shape).astype(np.float32)
    repacked = pack_state_with_kv(blob, k_new=k_new, v_new=v_new)
    assert len(repacked) == len(blob)

    parsed2 = parse_state(repacked)
    np.testing.assert_array_equal(parsed2["pos"], parsed["pos"])
    np.testing.assert_allclose(parsed2["k"], 0.0, atol=0.0)
    np.testing.assert_allclose(parsed2["v"], v_new, atol=tol, rtol=tol)


def test_kvcells_rejects_quantized_and_trailing_bytes():
    k = np.zeros((2, 3, 8), dtype=np.float32)
    v = np.zeros((2, 3, 8), dtype=np.float32)

    q8_blob = _build_synthetic_kv_blob([0, 1, 2], k, v, fmt="0.3.37", k_type=8, v_type=1)
    with pytest.raises(ValueError, match="quantized"):
        parse_state(q8_blob)

    q4_blob = _build_synthetic_kv_blob([0, 1, 2], k, v, fmt="0.3.16", k_type=1, v_type=2)
    with pytest.raises(ValueError, match="quantized"):
        parse_state(q4_blob)

    good = _build_synthetic_kv_blob([0, 1, 2], k, v, fmt="0.3.37", k_type=1, v_type=1)
    with pytest.raises(ValueError, match="parsed"):
        parse_state(good + b"\x00")


def test_kvcells_shift_guards_missing_kv_self_update_and_bytes_per_cell():
    events: list[str] = []

    class FakeL0337:
        def llama_get_memory(self, ctx):
            return "MEM"

        def llama_memory_seq_pos_min(self, mem, seq):
            return 2

        def llama_memory_seq_pos_max(self, mem, seq):
            return 5

        def llama_memory_seq_add(self, mem, seq, p0, p1, delta):
            events.append(f"add:{delta}")

    shift(FakeL0337(), "CTX", 1, delta=3, apply=True)
    assert events == ["add:3"]
    assert kv_bytes_per_cell(4, 2, 16, 16, bytes_per_el=2) == 4 * 2 * 32 * 2


# ---------------------------------------------------------------------------
# gpu helpers
# ---------------------------------------------------------------------------

def test_gpu_helpers_and_watch():
    dirs = add_cuda_dll_dirs()
    assert isinstance(dirs, list)

    info = gpu_info()
    assert info is None or {"name", "used_mib", "free_mib", "total_mib", "driver"} <= set(info)

    snaps = iter(
        [
            {"name": "FakeGPU", "used_mib": 1000.0, "free_mib": 7000.0, "total_mib": 8000.0, "driver": "550.0"},
            {"name": "FakeGPU", "used_mib": 2500.0, "free_mib": 5500.0, "total_mib": 8000.0, "driver": "550.0"},
            {"name": "FakeGPU", "used_mib": 1800.0, "free_mib": 6200.0, "total_mib": 8000.0, "driver": "550.0"},
        ]
    )
    with GpuWatch(query_fn=lambda: next(snaps)) as watch:
        watch.sample()
    d = watch.to_dict()
    assert d["available"] is True
    assert d["name"] == "FakeGPU"
    assert d["start_used_mib"] == 1000.0
    assert d["end_used_mib"] == 1800.0
    assert d["peak_used_mib"] == 2500.0
    assert d["min_free_mib"] == 5500.0
    assert d["delta_used_mib"] == 800.0
    assert d["samples"] == 3
    assert d["problem"] is None

    # Exceeding budget_gib sets problem
    over = GpuWatch(
        budget_gib=2.0,
        query_fn=lambda: {"name": "FakeGPU", "used_mib": 2500.0, "free_mib": 5500.0, "total_mib": 8000.0, "driver": "550.0"},
    )
    over.sample()
    assert over.problem is not None and "over budget" in over.problem
    assert over.to_dict()["problem"] == over.problem

    # MockBackend.kv_roundtrip_check genuinely exercises kvcells blob serialization
    mb = MockBackend(n_layer=4, n_embd=32, seed=0)
    rt = mb.kv_roundtrip_check(mb.tokenize("hello world roundtrip"))
    assert rt["ok"] is True
    assert rt["blob_format"] == "mock-0.3.37"
    assert rt["n_cells"] >= 2


def cvec_changed_layers(backend, il: int = 1, scale: float = 4.0) -> list[bool]:
    """Which resid layers (l_out-0..l_out-(L-1)) move when only cvec row il-1 is set."""
    info = backend.info
    toks = backend.tokenize("steering parity check", add_bos=True)
    base = backend.forward(toks, points=("resid",), at="last", return_logits=False).resid
    buf = np.zeros((info.n_layer - 1, info.n_embd), dtype=np.float32)
    buf[il - 1] = scale
    backend.set_cvec(buf, strength=1.0)
    try:
        steered = backend.forward(toks, points=("resid",), at="last", return_logits=False).resid
    finally:
        backend.set_cvec(None)
    return [bool(np.max(np.abs(steered[l] - base[l])) > 1e-6) for l in range(info.n_layer)]


def test_mock_cvec_row_il_lands_in_l_out_il():
    """llama.cpp adds row il-1 to l_out-il: row 0 leaves l_out-0 untouched (tiny test checks the real one)."""
    mb = MockBackend(n_layer=4, n_embd=16, seed=0)
    assert cvec_changed_layers(mb, il=1) == [False, True, True, True]
    assert cvec_changed_layers(mb, il=3) == [False, False, False, True]
