"""T1/T2 + frozen STQ linear Tier A (PLAN v2 §4-§5). Fixtures come from the PyTorch spec (tools/make_stq_fixtures.py,
dsv41/stq.py decode_ref + exl3.exl3_base). GPU tests decode with the Metal kernel."""
import glob
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import stq
from exl3_mlx.stq_linear import stq_base, stq_linear, stq_linear_packed

FIX = Path(__file__).resolve().parent.parent / "fixtures" / "stq"
BIG = Path(__file__).resolve().parent.parent / "fixtures" / "big"
MANIFEST = json.loads((FIX / "MANIFEST.json").read_text())
DECODE_CASES = sorted(c for c in MANIFEST["cases"] if c.startswith(("real_", "syn_", "r6_")))
LIN_CASES = sorted(c for c in MANIFEST["cases"] if c.startswith("lin_") and not c.startswith("lin_real_"))
REAL_LIN_CASES = sorted(c for c in MANIFEST["cases"] if c.startswith("lin_real_"))
PACK = Path(os.environ.get("KFORGE_PACK", os.path.expanduser(
    "~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw")))


def _load(name):
    return dict(np.load(FIX / f"{name}.npz"))


def _dec(d):
    t = stq.TABLES[str(d["table"])]
    return stq.StqDecode(t.codebook, int(d["window"]), t.name)


# ---------- T2: tables, digests, refusal ----------
def test_table_digests_match_spec_and_config():
    for name, t in stq.TABLES.items():
        assert stq.table_digest(t) == t.digest == MANIFEST["digests"][name]


def test_from_block_refuses_wrong_digest_table_window_codebook():
    ok = {"format": "stq", "codebook": "pair1", "window": 16, "codebook_table": "pair1-w16-v1",
          "codebook_digest": "c089b4eb"}
    assert stq.StqDecode.from_block(ok).table == "pair1-w16-v1"
    for bad in ({"codebook_digest": "deadbeef"}, {"codebook_table": "nope"}, {"window": 15},
                {"codebook": "spec1"}, {"format": "exl3"}):
        with pytest.raises(ValueError):
            stq.StqDecode.from_block({**ok, **bad})
    with pytest.raises(ValueError):
        stq.check_rate(25)
    with pytest.raises(ValueError):
        stq.StqDecode("std1", 16, "std1").row(22)  # std1 has no n=22 row


def _hss_py(u32):  # independent scalar implementation of halfSumScaled
    lo = np.array([u32 & 0xFFFF], dtype=np.uint16).view(np.float16)[0]
    hi = np.array([(u32 >> 16) & 0xFFFF], dtype=np.uint16).view(np.float16)[0]
    s = np.float16(np.float32(lo) + np.float32(hi))
    return np.float16(np.float32(s) * np.float32(4096))


@pytest.mark.parametrize("table,window,n", [("pair1-w16-v1", 16, 24), ("pair1-w16-v1", 16, 40),
                                            ("spec1-w15", 15, 64), ("std1", 12, 30)])
def test_lut_matches_scalar_formula(table, window, n):
    t = stq.TABLES[table]
    dec = stq.StqDecode(t.codebook, window, table)
    lut = stq.lut_numpy(dec, n)
    rng = np.random.default_rng(n)
    for code in rng.integers(0, 65536, size=200):
        cw = int(code) & ((1 << window) - 1)
        if dec.is_pair:
            mult, rot, m0, m1 = dec.row(n)
            p = (cw * mult) & 0xFFFFFFFF
            w0 = _hss_py(p & m0)
            w1 = _hss_py((((p << rot) | (p >> (32 - rot))) & 0xFFFFFFFF) & m1)
            assert lut[code].view(np.uint16) == np.float16(w0).view(np.uint16)
            assert lut[65536 + code].view(np.uint16) == np.float16(w1).view(np.uint16)
        else:
            mult, mask = dec.row(n)
            assert lut[code].view(np.uint16) == _hss_py(((cw * mult) & 0xFFFFFFFF) & mask).view(np.uint16)


# ---------- T1: bit-exact decode ----------
@pytest.mark.gpu
@pytest.mark.parametrize("case", DECODE_CASES)
def test_decode_bitexact(case):
    d = _load(case)
    m = stq.decode(mx.array(d["packed"]), _dec(d))
    got = np.array(m).view(np.int16)
    assert got.shape == d["M_bits"].shape
    assert np.array_equal(got, d["M_bits"]), f"{case}: {int((got != d['M_bits']).sum())} weights differ"


@pytest.mark.gpu
def test_planted_defect_wrong_window_or_pair_turns_red():
    """The decode check must notice a wrong window mask and a wrong pair flag (it is not vacuous)."""
    d = _load(next(c for c in DECODE_CASES if c.startswith("syn_spec1-w15_w15_n64")))
    wrong = stq.StqDecode("spec1", 16, "spec1-w15")
    assert not np.array_equal(np.array(stq.decode(mx.array(d["packed"]), wrong)).view(np.int16), d["M_bits"])
    p = _load(next(c for c in DECODE_CASES if c.startswith("syn_pair1-w16-v1_w16_n40")))
    as_hash = stq.StqDecode("spec1", 16, "spec1-w16")  # same window, no pairing
    assert not np.array_equal(np.array(stq.decode(mx.array(p["packed"]), as_hash)).view(np.int16), p["M_bits"])


@pytest.mark.gpu
@pytest.mark.skipif(not BIG.exists(), reason="full-size fixtures not present (make_stq_fixtures.py --big)")
@pytest.mark.parametrize("path", sorted(glob.glob(str(BIG / "full_*.npz"))))
def test_decode_bitexact_full_matrix(path):
    d = dict(np.load(path))
    m = stq.decode(mx.array(d["packed"]), _dec(d))
    assert np.array_equal(np.array(m).view(np.int16), d["M_bits"])


# ---------- T1 off Apple GPUs: the array-ops decode (any backend) and the CUDA kernel (CUDA hosts) ----------
@pytest.mark.parametrize("case", DECODE_CASES)
def test_decode_ops_bitexact(case):
    d = _load(case)
    got = np.array(stq.decode_ops(mx.array(d["packed"]), _dec(d))).view(np.int16)
    assert got.shape == d["M_bits"].shape
    assert np.array_equal(got, d["M_bits"]), f"{case}: {int((got != d['M_bits']).sum())} weights differ"


def test_decode_ops_chunked_equals_whole_and_planted_defect_turns_red():
    d = _load(next(c for c in DECODE_CASES if c.startswith("syn_pair1-w16-v1_w16_n40")))
    whole = np.array(stq.decode_ops(mx.array(d["packed"]), _dec(d)))
    one_tile_row = np.array(stq.decode_ops(mx.array(d["packed"]), _dec(d), max_elems=1))  # one tile row per chunk
    assert np.array_equal(whole.view(np.int16), one_tile_row.view(np.int16))
    as_hash = stq.StqDecode("spec1", 16, "spec1-w16")  # same window, no pairing
    assert not np.array_equal(np.array(stq.decode_ops(mx.array(d["packed"]), as_hash)).view(np.int16), d["M_bits"])


def test_decode_backend_dispatch(monkeypatch):
    monkeypatch.setattr(stq.mx.metal, "is_available", lambda: False)
    monkeypatch.setattr(stq.mx.cuda, "is_available", lambda: False)
    monkeypatch.delenv("STQ_DECODE", raising=False)
    assert stq.decode_backend() == "ops"
    d = _load(DECODE_CASES[0])
    assert np.array_equal(np.array(stq.decode(mx.array(d["packed"]), _dec(d))).view(np.int16), d["M_bits"])
    monkeypatch.setenv("STQ_DECODE", "cuda")
    assert stq.decode_backend() == "cuda"
    monkeypatch.delenv("STQ_DECODE")
    monkeypatch.setattr(stq.mx.cuda, "is_available", lambda: True)
    assert stq.decode_backend() == "cuda"  # the default on CUDA hosts
    monkeypatch.setenv("STQ_DECODE", "ops")
    assert stq.decode_backend() == "ops"


@pytest.mark.skipif(not (hasattr(mx, "cuda") and mx.cuda.is_available()), reason="needs MLX's CUDA backend")
@pytest.mark.parametrize("case", DECODE_CASES)
def test_decode_cuda_kernel_bitexact(case, monkeypatch):
    monkeypatch.setenv("STQ_DECODE", "cuda")
    d = _load(case)
    got = np.array(stq.decode(mx.array(d["packed"]), _dec(d))).view(np.int16)
    assert np.array_equal(got, d["M_bits"]), f"{case}: {int((got != d['M_bits']).sum())} weights differ"


# ---------- frozen linear, Tier A (fp32) ----------
def _rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


@pytest.mark.gpu
@pytest.mark.parametrize("case", LIN_CASES)
def test_linear_forward_backward_tier_a(case):
    d = _load(case)
    m = mx.array(d["M_bits"]).view(mx.float16)
    suh, svh = mx.array(d["suh"]), mx.array(d["svh"])
    x, g = mx.array(d["x"]), mx.array(d["g"])
    y = stq_linear(x, m, suh, svh)
    assert _rel(y, d["y"]) <= 1e-5
    dx = mx.grad(lambda z: (stq_linear(z, m, suh, svh) * g).sum())(x)
    assert _rel(dx, d["dx"]) <= 1e-5
    # the packed variant (re-decode in backward) is identical
    yp = stq_linear_packed(x, mx.array(d["packed"]), suh, svh, _dec(d))
    dxp = mx.grad(lambda z: (stq_linear_packed(z, mx.array(d["packed"]), suh, svh, _dec(d)) * g).sum())(x)
    assert np.array_equal(np.array(yp), np.array(y)) and np.array_equal(np.array(dxp), np.array(dx))


@pytest.mark.gpu
@pytest.mark.parametrize("case", LIN_CASES)
def test_linear_vjp_matches_autodiff_and_fd(case):
    d = _load(case)
    m = mx.array(d["M_bits"]).view(mx.float16)
    suh, svh = mx.array(d["suh"]), mx.array(d["svh"])
    x, g = mx.array(d["x"]), mx.array(d["g"])
    custom = mx.grad(lambda z: (stq_linear(z, m, suh, svh) * g).sum())(x)
    auto = mx.grad(lambda z: (stq_base(z, m, suh, svh) * g).sum())(x)
    assert _rel(custom, auto) <= 1e-6
    loss = lambda z: (stq_linear(z, m, suh, svh) * g).sum()
    rng = np.random.default_rng(7)
    for _ in range(4):
        v = mx.array(rng.standard_normal(x.shape).astype(np.float32))
        eps = 1e-2
        fd = (loss(x + eps * v) - loss(x - eps * v)).item() / (2 * eps)
        an = (custom * v).sum().item()
        assert abs(fd - an) / max(abs(an), 1e-6) <= 1e-3


def _fp8_e4m3_roundtrip(x):
    """Simulated E4M3 rounding (3 mantissa bits, min normal exponent -6, saturate at 448) — the inherited trunk's
    input quantisation (D1)."""
    a = np.asarray(x, np.float32)
    s, v = np.sign(a), np.minimum(np.abs(a), 448.0)
    e = np.floor(np.log2(np.maximum(v, 2.0 ** -9)))
    q = 2.0 ** (np.maximum(e, -6) - 3)
    return (s * np.round(v / q) * q).astype(np.float32)


@pytest.mark.gpu
def test_planted_defect_fp8_input_quant_fails_tier_a():
    """D1 / planted defect P1: an fp8 input round trip on the STQ trunk linear must break the Tier A tolerance."""
    d = _load("lin_trunk_L36_wq_a")
    m = mx.array(d["M_bits"]).view(mx.float16)
    y = stq_linear(mx.array(_fp8_e4m3_roundtrip(d["x"])), m, mx.array(d["suh"]), mx.array(d["svh"]))
    assert _rel(y, d["y"]) > 1e-5


# ---------- R6: full-size decodes by sha256, expert map, real-K linear on real-magnitude rows ----------
def _need_pack(shard):
    if not (PACK / shard).exists():
        pytest.fail(f"{shard} not in KFORGE_PACK={PACK} (a missing pack is a failure, not a skip: R6)")


@pytest.mark.gpu
@pytest.mark.parametrize("tag", sorted(MANIFEST["full_decode_sha256"]))
def test_full_decode_sha256(tag):
    import hashlib
    d = MANIFEST["full_decode_sha256"][tag]
    _need_pack(d["shard"])
    packed, _, _ = stq.read_stq_linear(str(PACK / d["shard"]), d["base"], d["bank"])
    t = stq.TABLES[d["table"]]
    m = stq.decode(mx.array(packed), stq.StqDecode(t.codebook, d["window"], t.name))
    assert list(m.shape) == d["shape"]
    assert hashlib.sha256(np.array(m).view(np.int16).tobytes()).hexdigest() == d["sha256_f16_bits"], tag


@pytest.mark.parametrize("layer", ["36", "37", "38", "39"])
def test_expert_bank_map_matches_spec(layer):
    em = MANIFEST["expert_map"][layer]
    _need_pack(f"model-layer-{layer}.safetensors")
    sizes = stq.layer_group_sizes(str(PACK / f"model-layer-{layer}.safetensors"), int(layer))
    assert sizes == em["group_sizes"]
    assert [list(stq.expert_bank(sizes, e)) for e in range(sum(sizes))] == em["map"]


def _per_row_rel_l2(got, ref):
    """max over rows of each row's own rel-L2: a small-magnitude row is judged against itself, not against the
    massive-activation rows (R6). (A per-channel max/max metric was tried and rejected: it flags fp32 sum-order noise
    at cancellation points next to |x| ~ 3e5 channels; per row the error is ~1.3e-6.)"""
    got, ref = np.asarray(got, np.float64), np.asarray(ref, np.float64)
    return float(max(np.linalg.norm(got[i] - ref[i]) / max(np.linalg.norm(ref[i]), 1e-30) for i in range(ref.shape[0])))


def _bf16_within_1ulp(got, ref):
    """Fraction of elements within 1 bf16 ulp after rounding both to bf16 (the single table's bf16-boundary metric)."""
    gb = np.array(mx.array(np.asarray(got, np.float32)).astype(mx.bfloat16).astype(mx.float32), np.float64)
    rb = np.array(mx.array(np.asarray(ref, np.float32)).astype(mx.bfloat16).astype(mx.float32), np.float64)
    ulp = np.exp2(np.floor(np.log2(np.maximum(np.abs(rb), 1e-38))) - 7)
    return float(np.mean(np.abs(gb - rb) <= ulp))


@pytest.mark.gpu
@pytest.mark.parametrize("case", REAL_LIN_CASES)
def test_linear_real_k_real_magnitude_rows(case):
    d = _load(case)
    _need_pack(str(d["shard"]))
    packed, su, sv = stq.read_stq_linear(str(PACK / str(d["shard"])), str(d["base"]), int(d["bank"]))
    t = stq.TABLES[str(d["table"])]
    m = stq.decode(mx.array(packed), stq.StqDecode(t.codebook, int(d["window"]), t.name))
    suh, svh = mx.array(su.astype(np.float32)), mx.array(sv.astype(np.float32))
    x, g = mx.array(d["x"]), mx.array(d["g"])
    y = stq_linear(x, m, suh, svh)
    dx = mx.grad(lambda z: (stq_linear(z, m, suh, svh) * g).sum())(x)
    assert float(np.abs(d["x"]).max()) > 1e3  # real massive-activation channels are present
    for got, ref in ((y, d["y"]), (dx, d["dx"])):
        assert _per_row_rel_l2(got, ref) <= 1e-5, _per_row_rel_l2(got, ref)
        assert _bf16_within_1ulp(got, ref) >= 0.999, _bf16_within_1ulp(got, ref)



def test_read_tensor_refuses_integer_dtypes():
    """read_tensor is float-only: a U32/U8 code-word tensor must raise, not be numerically widened (lossy)."""
    shard = PACK / "model-globals.safetensors"
    if not shard.exists():
        pytest.fail(f"{shard} missing (a missing pack is a failure, not a skip: R6)")
    hdr = stq.st_header(str(shard))[1]
    ints = [k for k, v in hdr.items() if k != "__metadata__" and v["dtype"] in ("U32", "U8", "U16", "I32")]
    assert ints, "expected an integer tensor in model-globals (e.g. embed code words)"
    with pytest.raises(TypeError):
        stq.read_tensor(str(shard), ints[0])
