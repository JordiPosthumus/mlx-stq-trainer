"""CPU tests of the repair-pilot trainer branch (repair-rt-m5-fast): the LoRA rounding mode (--lora-round) and the fast-
path flags ported from b20-fast (--fast-*), on the pilot config (LoRA on wq_a / wq_b / wo_b, rank 16, alpha 32, no shared
expert sites, no comp_wkv). No GPU, no pack, no real model: block.STQ toy bases, test_block_synthetic's real Layer on
synthetic weights (+ a real expert-bank file read by the real LayerWeights.read_raw / decode_raw, stq.decode replaced by
a CPU stand-in), and test_b20_sft_diff's FakeB20 harness for main().

Rounding mode:
  (1) sushi mode equals sushi's formula bit for bit (dsv41_model.zig loraAdd: bf16(f32(bf16 base) + f32(bf16(scale z))))
      against a numpy re-implementation of the bf16 RNE casts and an MLX op-for-op re-implementation of loraAdd, incl.
      deltas below half a bf16 ulp of the base (dropped) and above (kept);
  (2) trainer mode is the original formula bit for bit, and the default;
  (3) the sushi-mode gradient is finite and nonzero, and equals the trainer-mode VJP for the same cotangent (astype is
      the identity in MLX's backward);
  plus: B = 0 gives the same bits in both modes (scale-0 references stay valid), every LoRA product of the trainer's
  modules lives in block.lora_apply (the class, not one site), every adapted site goes through it.
Fast path: every flag defaults OFF; prefetch / lazy_decode / expert_f32 / expert_cache / spec_batch (with and without
comp_wkv) / rpp 4 bit-identical to OFF on the CPU stream in both rounding modes; compile close (its bit-identity is a
GPU property checked by tools/rt_fastpath_check.py); main() with flags gives the same steps and adapter as without,
and an all-default run writes the original run.json; tools/rt_fastpath_check.py end to end on the fake."""
import io
import json
import re
import sys
import time
import tokenize
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "tools"))
import test_block_synthetic as SB  # noqa: E402
import test_b20_sft_diff as SD  # noqa: E402
import test_rt_sft_full as RT  # noqa: E402
import rt_fastpath_check as FC  # noqa: E402

from exl3_mlx import block, stq  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.block import Layer, LayerWeights  # noqa: E402

B = SD.B
PILOT_SITES = ("wq_a", "wq_b", "wo_b")
mx.set_default_device(mx.cpu)


@pytest.fixture(autouse=True)
def _cpu_and_reset():
    block.set_fast()
    block.set_lora_round()
    with mx.stream(mx.cpu):
        yield
    block.set_fast()
    block.set_lora_round()


# ------------------------------------------------------------------------------------------------ bf16 in numpy
def bf16_round(f32):
    """float32 -> bf16 (round to nearest, ties to even), returned as the float32 holding the bf16 value."""
    u = np.ascontiguousarray(f32, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint32) << 16
    return r.astype(np.uint32).view(np.float32)


def bits(a):
    """The bit pattern of an MLX bf16 / f32 array, as uint32 of its exact float32 value."""
    return np.array(a.astype(mx.float32)).view(np.uint32)


def _toy(seed=0, din=128, dout=256, rows=8, rank=16, b_std=2e-3, x_dtype=mx.bfloat16):
    g = np.random.default_rng(seed)
    base = block.STQ(mx.array((0.05 * g.standard_normal((din, dout))).astype(np.float16)),
                     mx.array((1 + 0.1 * g.standard_normal(din)).astype(np.float32)),
                     mx.array((1 + 0.1 * g.standard_normal(dout)).astype(np.float32)))
    x = mx.array(g.standard_normal((rows, din)).astype(np.float32)).astype(x_dtype)
    a = mx.array((g.uniform(-1, 1, (din, rank)) / np.sqrt(din)).astype(np.float32))
    b = mx.array((b_std * g.standard_normal((rank, dout))).astype(np.float32))
    return base, x, a, b


def sushi_numpy(base_f32, z, scale):
    """dsv41_model.zig loraAdd with bf16 x / base: d = bf16(f32(z * scale)); y = bf16(f32(bf16(base)) + f32(d))."""
    d = bf16_round(np.float32(scale) * np.asarray(z, np.float32))
    bb = bf16_round(np.asarray(base_f32, np.float32))
    return bf16_round((bb + d).astype(np.float32))


def sushi_mlx(base, x, a, b, scale):
    """loraAdd op for op in MLX (astype(x, f32) @ A @ B, * scale, astype(x dtype), astype(base dtype), add)."""
    base_y = base(x)  # the projection of x in x's dtype (sushi's `base`)
    z = (x.astype(mx.float32) @ a) @ b
    d = (z * mx.array(scale, dtype=mx.float32)).astype(x.dtype)
    return base_y + d.astype(base_y.dtype)


# ------------------------------------------------------------------------------------------------ (2) default / trainer
def test_lora_round_default_is_trainer_and_unknown_refused():
    assert block.LORA_ROUND == ["trainer"] and block.LORA_ROUNDS == ("trainer", "sushi")
    with pytest.raises(ValueError):
        block.set_lora_round("bf16")
    assert block.set_lora_round("sushi") == "sushi" and block.LORA_ROUND[0] == "sushi"
    block.set_lora_round()
    assert block.LORA_ROUND[0] == "trainer"
    a = B.parse_args(RT._argv())
    assert a.lora_round == "trainer"


@pytest.mark.parametrize("x_dtype", [mx.bfloat16, mx.float32])
def test_trainer_mode_is_the_original_formula_bit_for_bit(x_dtype):
    base, x, a, b = _toy(1, x_dtype=x_dtype)
    want = (base.f32(x) + 2.0 * ((x.astype(mx.float32) @ a) @ b)).astype(x.dtype)  # db2bb76 block.lora_apply
    got_default = block.lora_apply(base, x, a, b, 2.0)
    block.set_lora_round("trainer")
    got = block.lora_apply(base, x, a, b, 2.0)
    assert got.dtype == x_dtype and np.array_equal(bits(got), bits(want)) and np.array_equal(bits(got_default), bits(want))


# ------------------------------------------------------------------------------------------------ (1) sushi formula
def test_sushi_mode_bit_exact_random_and_differs_from_trainer():
    base, x, a, b = _toy(2, b_std=5e-3)
    block.set_lora_round("sushi")
    got = block.lora_apply(base, x, a, b, 2.0)
    z = (x.astype(mx.float32) @ a) @ b  # the GEMMs are not under test: both sides use MLX's z and base_f32
    want = sushi_numpy(np.array(base.f32(x)), np.array(z), 2.0)
    assert got.dtype == mx.bfloat16
    assert np.array_equal(bits(got), want.view(np.uint32))
    assert np.array_equal(bits(got), bits(sushi_mlx(base, x, a, b, 2.0)))
    block.set_lora_round("trainer")
    tr = block.lora_apply(base, x, a, b, 2.0)
    n_diff = int((bits(tr) != bits(got)).sum())
    assert 0 < n_diff < got.size  # the two roundings differ on some elements, agree on most


def _ulp_toward(v_bf16, sign):
    """Distance from bf16 value v to its bf16 neighbour in direction sign (float32 numpy)."""
    u = np.ascontiguousarray(v_bf16, np.float32).view(np.uint32) >> 16
    pos = v_bf16 > 0
    step = np.where((sign > 0) == pos, 1, -1).astype(np.int64)  # away from zero = +1 on the magnitude bits
    nb = ((u.astype(np.int64) + step).astype(np.uint32) << 16).view(np.float32)
    return np.abs(nb - v_bf16)


def test_sushi_mode_drops_sub_half_ulp_deltas_and_keeps_larger_ones():
    """x = e_0, a = e_0 (rank 1): z = b exactly, so the delta per column is chosen in units of the base's own bf16 ulp
    (all multiples are exact in bf16). A delta below half an ulp is dropped by sushi (y == bf16(base)); above, kept."""
    din, dout, scale = 128, 128, 2.0
    base, _, _, _ = _toy(3, din=din, dout=dout, rows=1)
    x = mx.array(np.eye(1, din, dtype=np.float32)).astype(mx.bfloat16)
    a = mx.array(np.eye(din, 1, dtype=np.float32))
    base_f32 = np.array(base.f32(x))[0]
    bb = bf16_round(base_f32)
    mults = np.array([0.125, 0.25, 0.375, -0.125, -0.25, 0.75, 1.0, 1.5, 3.0, -0.75, -1.0, -3.0] * 11)[:dout]
    up = _ulp_toward(bb, np.ones_like(bb))
    delta = (mults * up).astype(np.float32)  # exact in bf16 (<= 3 significant bits times a power of two)
    assert np.array_equal(bf16_round(delta), delta)
    b = mx.array((delta / np.float32(scale))[None, :])
    block.set_lora_round("sushi")
    y = block.lora_apply(base, x, a, b, scale)
    got = np.array(y.astype(mx.float32))[0]
    z = np.array((x.astype(mx.float32) @ a) @ b)[0]
    assert np.array_equal(z * np.float32(scale), delta)  # the toy really delivers the chosen deltas
    assert np.array_equal(got.view(np.uint32), sushi_numpy(base_f32, z, scale).view(np.uint32))
    assert np.array_equal(bits(y), bits(sushi_mlx(base, x, a, b, scale)))
    half = 0.5 * _ulp_toward(bb, np.sign(delta))
    dropped = np.abs(delta) < half
    kept = np.abs(delta) > half
    assert dropped.sum() >= 30 and kept.sum() >= 30
    assert np.array_equal(got[dropped], bb[dropped])            # below half an ulp: sushi serves the bare base
    assert np.all(got[kept] != bb[kept])                        # above: the delta lands
    # the trainer's single rounding keeps some of the sub-half deltas sushi drops (that is the mismatch being fixed)
    block.set_lora_round("trainer")
    tr = np.array(block.lora_apply(base, x, a, b, scale).astype(mx.float32))[0]
    assert np.array_equal(tr.view(np.uint32), bf16_round(base_f32 + delta).view(np.uint32))
    assert np.any(tr[dropped] != bb[dropped])


def test_sushi_mode_f32_input_equals_trainer():
    """With fp32 x (and so an fp32 base) every cast is the identity: both modes give the same fp32 sum."""
    base, x, a, b = _toy(4, x_dtype=mx.float32)
    block.set_lora_round("sushi")
    s = block.lora_apply(base, x, a, b, 2.0)
    block.set_lora_round("trainer")
    t = block.lora_apply(base, x, a, b, 2.0)
    assert s.dtype == mx.float32 and np.array_equal(bits(s), bits(t))


def test_b_zero_same_bits_in_both_modes():
    """Scale-0 / B = 0 references (step-0 check, --ref-dir reuse) do not depend on the rounding mode."""
    base, x, a, b = _toy(5)
    b0 = mx.zeros(b.shape, dtype=mx.float32)
    outs = {}
    for m in block.LORA_ROUNDS:
        block.set_lora_round(m)
        outs[m] = (bits(block.lora_apply(base, x, a, b0, 2.0)), bits(block.lora_apply(base, x, a, b, 0.0)))
    assert all(np.array_equal(p, q) for p, q in zip(outs["trainer"], outs["sushi"]))
    assert np.array_equal(outs["sushi"][0], bits(base(x)))


# ------------------------------------------------------------------------------------------------ (3) gradients
def test_sushi_gradient_finite_nonzero_and_astype_is_identity_in_backward():
    base, x, a, b = _toy(6)
    cot = mx.array(np.random.default_rng(7).standard_normal((x.shape[0], 256)).astype(np.float32)).astype(mx.bfloat16)
    grads = {}
    for m in block.LORA_ROUNDS:
        block.set_lora_round(m)
        _, g = mx.vjp(lambda x_, a_, b_: block.lora_apply(base, x_, a_, b_, 2.0), [x, a, b], [cot])
        mx.eval(g)
        grads[m] = [np.array(t.astype(mx.float32)) for t in g]
    for t in grads["sushi"]:
        assert np.all(np.isfinite(t)) and np.any(t != 0)
    # same cotangent -> same bits: the extra astype / bf16 add of the sushi forward pass the cotangent through unchanged
    assert all(np.array_equal(p.view(np.uint32), q.view(np.uint32)) for p, q in zip(grads["sushi"], grads["trainer"]))


def _pilot_lora(W, r=16, seed=5):
    return {k: v for k, v in SB._lora(W, r=r, seed=seed).items() if k in PILOT_SITES}


def test_pilot_block_sushi_mode_grads_finite_nonzero_and_values_move():
    """The real Layer forward/backward (synthetic weights) on the pilot sites: sushi grads finite and nonzero for every
    A and B; outputs differ from trainer mode with a nonzero B and are identical with B = 0."""
    W = SB.SynthW()
    lora = _pilot_lora(W)
    rows = [SB._inputs(5), SB._inputs(6, s=40)]
    block.set_lora_round("sushi")
    o_s, _, dh_s, _, g_s = SB._run(W, lora, True, rows)
    for row in g_s:
        assert set(row) == set(PILOT_SITES)
        for site, (da, db) in row.items():
            for t in (da, db):
                t = np.array(t)
                assert np.all(np.isfinite(t)) and np.any(t != 0), site
    block.set_lora_round("trainer")
    o_t, _, dh_t, _, _ = SB._run(W, lora, True, rows)
    assert any(not mx.array_equal(p, q).item() for p, q in zip(o_s, o_t))
    zero = {k: (a_, mx.zeros(b_.shape, dtype=b_.dtype)) for k, (a_, b_) in lora.items()}
    outs = {}
    for m in block.LORA_ROUNDS:
        block.set_lora_round(m)
        o, n, dh, dp, g = SB._run(W, zero, True, rows)
        outs[m] = list(o) + list(n) + list(dh) + list(dp) + [t for r in g for k in sorted(r) for t in r[k]]
    assert all(mx.array_equal(p, q).item() for p, q in zip(outs["trainer"], outs["sushi"]))


@pytest.mark.parametrize("sites", [PILOT_SITES, ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "w1", "w3", "w2")])
def test_every_adapted_site_goes_through_lora_apply(monkeypatch, sites):
    W = SB.SynthW()
    names = {id(getattr(W, s)): s for s in ("wq_a", "wq_b", "wkv", "wo_b", "w1", "w3", "w2")}
    names.update({id(m): "wo_a" for m in W.wo_a})
    seen, real = set(), block.lora_apply

    def spy(base, x, a, b, scale):
        seen.add(names.get(id(base), "?"))
        return real(base, x, a, b, scale)
    monkeypatch.setattr(block, "lora_apply", spy)
    lora = {k: v for k, v in SB._lora(W).items() if k in sites}
    block.set_lora_round("sushi")
    SB._run(W, lora, True, [SB._inputs(5)])
    assert seen == set(sites)


def _code_only(path):
    """The file's source with every comment and string token blanked (docstrings mention the formula)."""
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(path.read_text()).readline):
        if tok.type not in (tokenize.COMMENT, tokenize.STRING):
            out.append((tok.start[0], tok.string))
    lines = {}
    for ln, s in out:
        lines.setdefault(ln, []).append(s)
    return {ln: " ".join(v) for ln, v in lines.items()}


def test_every_lora_product_of_the_trainer_lives_in_lora_apply():
    """Fix the class: a LoRA product (x @ a) @ b anywhere in the trainer's modules other than block.lora_apply would be a
    site the rounding mode does not reach. linear.py / native.py are the legacy single-matrix STQLinear / mlx-lm paths,
    not imported by the B20 / RT trainer."""
    pat = re.compile(r"@\s*[\w.\[\]]+\s*\)\s*@")
    files = [p for p in (ROOT / "src" / "exl3_mlx").rglob("*.py") if p.name not in ("linear.py", "native.py")]
    files += [ROOT / "tools" / n for n in ("b20_r0_train.py", "r0_train.py", "r0b_objective.py", "rt_fastpath_check.py")]
    hits = []
    for p in files:
        for ln, code in _code_only(p).items():
            if pat.search(code):
                hits.append((p.relative_to(ROOT).as_posix(), code.strip()))
    assert hits == [("src/exl3_mlx/block.py", "z = ( x . astype ( mx . float32 ) @ a ) @ b")], hits
    import inspect
    assert "lora_apply" in inspect.getsource(T._CompLoRA.__call__) and "lora_apply" in inspect.getsource(T.comp_tail)


def test_comp_lora_hook_follows_the_mode():
    base, x, a, b = _toy(8)
    hook = T._CompLoRA(base, a, b, 2.0)
    for m in block.LORA_ROUNDS:
        block.set_lora_round(m)
        assert np.array_equal(bits(hook(x)), bits(block.lora_apply(base, x, a, b, 2.0)))
    block.set_lora_round("sushi")
    assert np.array_equal(bits(hook(x)), bits(sushi_mlx(base, x, a, b, 2.0)))


# ------------------------------------------------------------------------------------------------ fast-path flags
def _fake_decode(packed, dec):
    """CPU stand-in for the Metal decode: packed int16 [in/16, out/16, 256] -> fp16 M [in, out] (deterministic)."""
    p = np.array(packed).astype(np.float32)
    tk, tn, _ = p.shape
    m = p.reshape(tk, tn, 16, 16).transpose(0, 2, 1, 3).reshape(tk * 16, tn * 16) * np.float32(1e-4)
    return mx.array(m.astype(np.float16))


def _bank_file(tmp, layer=37, seed=0):
    g = np.random.default_rng(seed)
    t = {}
    for proj, (din, dout) in (("gate_proj", (SB.D, SB.INTER)), ("up_proj", (SB.D, SB.INTER)),
                              ("down_proj", (SB.INTER, SB.D))):
        base = f"model.layers.{layer}.mlp.switch_mlp.{proj}.g0"
        tr = g.integers(-500, 500, size=(SB.NEXP, din // 16, dout // 16, 256)).astype(np.int16).view(np.uint16)
        t[base + ".trellis"] = mx.array(tr)
        t[base + ".suh"] = mx.array((1 + 0.1 * g.standard_normal((SB.NEXP, din))).astype(np.float16))
        t[base + ".svh"] = mx.array((1 + 0.1 * g.standard_normal((SB.NEXP, dout))).astype(np.float16))
    p = tmp / f"model-layer-{layer}-{seed}.safetensors"
    mx.save_safetensors(str(p), t)
    return str(p)


class PackedW(SB.SynthW):
    """SynthW whose routed experts come from a real bank file through the real LayerWeights.read_raw / decode_raw."""
    expert = LayerWeights.expert
    read_raw = LayerWeights.read_raw
    decode_raw = LayerWeights.decode_raw

    def __init__(self, path, seed=0):
        super().__init__(seed)
        self.banks_path, self.expert_dec = path, None
        self.group_sizes = stq.layer_group_sizes(path, self.layer)


@pytest.fixture
def packed(tmp_path, monkeypatch):
    monkeypatch.setattr(stq, "decode", _fake_decode)
    return PackedW(_bank_file(tmp_path))


def _rows():
    return [SB._inputs(5), SB._inputs(6, s=40)]


def _flat(res):
    outs, nxt, dh, dp, g = res
    flat = list(outs) + list(nxt) + list(dh) + list(dp)
    for row in g:
        for k in sorted(row):
            flat.extend(row[k])
    return flat


def _same(a, b):
    return len(a) == len(b) and all(x.dtype == y.dtype and mx.array_equal(x, y).item() for x, y in zip(a, b))


def _close(a, b, tol=1e-4):
    for x, y in zip(a, b):
        x, y = np.array(x.astype(mx.float32)), np.array(y.astype(mx.float32))
        assert np.allclose(x, y, rtol=tol, atol=tol * max(1.0, float(np.abs(x).max()))), float(np.abs(x - y).max())


def _layer_run(W, lora, **flags):
    block.set_fast(**flags)
    try:
        return _flat(SB._run(W, lora, True, _rows()))
    finally:
        block.set_fast()


def test_every_flag_defaults_off_and_not_ported_flags_refused():
    assert block.FAST == block.FAST_DEFAULTS == {"prefetch": 0, "lazy_decode": False, "expert_f32": False,
                                                 "expert_cache_gb": 0.0, "compile": False}
    for bad in ({"group_rows": True}, {"gemm_dtype": "float16"}, {"bogus": 1}):
        with pytest.raises(ValueError):
            block.set_fast(**bad)
    a = B.parse_args(RT._argv())
    assert B.fast_config(a) == {} and a.fast_rpp is None
    assert not hasattr(a, "fast_group_rows")
    with pytest.raises(SystemExit):
        B.parse_args(RT._argv() + ["--fast-group-rows"])


def test_packed_harness_reads_the_bank_file(packed):
    block.STATS["bytes_read"] = 0
    ms = packed.expert(2)
    assert [m.m.shape for m in ms] == [(SB.D, SB.INTER), (SB.D, SB.INTER), (SB.INTER, SB.D)]
    assert all(m.m.dtype == mx.float16 for m in ms) and block.STATS["bytes_read"] > 0


@pytest.mark.parametrize("mode", ["trainer", "sushi"])
@pytest.mark.parametrize("flags", [{"prefetch": 3}, {"lazy_decode": True}, {"expert_f32": True},
                                   {"expert_cache_gb": 1.0}, {"prefetch": 2, "lazy_decode": True, "expert_f32": True,
                                                              "expert_cache_gb": 1.0}])
def test_exact_flags_bit_identical_on_cpu_pilot_sites(packed, flags, mode):
    block.set_lora_round(mode)
    lora = _pilot_lora(packed)
    off = _layer_run(packed, lora)
    on = _layer_run(packed, lora, **flags)
    assert _same(off, on), flags


def test_expert_f32_widens_once(packed):
    block.set_fast(expert_f32=True)
    assert all(m.m.dtype == mx.float32 for m in packed.expert(0))


def test_prefetch_reads_the_same_bytes(packed):
    lora = _pilot_lora(packed)
    block.STATS["bytes_read"] = 0
    _layer_run(packed, lora)
    b_off = block.STATS["bytes_read"]
    block.STATS["bytes_read"] = 0
    _layer_run(packed, lora, prefetch=2)
    assert block.STATS["bytes_read"] == b_off > 0


def test_expert_cache_hits_and_budget(packed):
    lora = _pilot_lora(packed)
    block.set_fast(expert_cache_gb=1.0)
    block.STATS["cache_hits"] = 0
    block.STATS["bytes_read"] = 0
    SB._run(packed, lora, True, _rows())  # forward reads every routed expert once; the backward hits the cache
    assert block.STATS["cache_hits"] > 0 and len(block._ECACHE) <= SB.NEXP
    reads = block.STATS["bytes_read"]
    SB._run(packed, lora, True, _rows())  # frozen banks: a second pass is served from the cache
    assert block.STATS["bytes_read"] == reads
    block.set_fast()
    assert not block._ECACHE and block._ECACHE_BYTES[0] == 0


def test_cache_put_evicts_other_layers_first_and_never_its_own_pass():
    block.clear_expert_cache()
    mk = lambda: [block.STQ(mx.zeros((10, 10), dtype=mx.float16), mx.zeros(10), mx.zeros(10)) for _ in range(3)]  # noqa: E731
    nb = 3 * (200 + 40 + 40)
    assert block._cache_put((("a", False), 0), mk(), 2 * nb) and block._cache_put((("a", False), 1), mk(), 2 * nb)
    assert block._cache_put((("b", False), 0), mk(), 2 * nb)  # evicts the oldest bank of layer a
    assert list(block._ECACHE) == [(("a", False), 1), (("b", False), 0)]
    assert block._cache_put((("b", False), 1), mk(), 2 * nb)  # evicts a/1, keeps b/0
    assert not block._cache_put((("b", False), 2), mk(), 2 * nb)  # only its own pass's banks are left: not cached
    assert list(block._ECACHE) == [(("b", False), 0), (("b", False), 1)] and block._ECACHE_BYTES[0] == 2 * nb
    block.clear_expert_cache()


def test_fast_paths_refuse_xexp():
    layer = Layer(SB.SynthW(), 2.0)
    block.set_fast(prefetch=1)
    with pytest.raises(ValueError):
        layer._fast_moe({0: {}})


def test_compile_close_on_cpu(packed):
    lora = _pilot_lora(packed)
    off = _layer_run(packed, lora)
    on = _layer_run(packed, lora, compile=True)
    assert len(off) == len(on)
    _close(off, on)


def test_compiled_activation_matches_eager_ops():
    g = np.random.default_rng(3)
    gate, up = (mx.array((4 * g.standard_normal((7, 16))).astype(np.float32)) for _ in range(2))
    w = mx.array(g.random((7, 1)).astype(np.float32))
    for lim, ww in ((10.0, w), (10.0, None), (0.0, w)):
        eg, eu = (mx.where(gate < lim, gate, lim), mx.clip(up, -lim, lim)) if lim > 0 else (gate, up)
        want = (eg * mx.sigmoid(eg)) * eu
        want = want * ww if ww is not None else want
        got = block._act_compiled(lim, ww is not None)(gate, up, *(() if ww is None else (ww,)))
        _close([want], [got], 1e-6)


@pytest.mark.parametrize("with_comp", [False, True])
def test_spec_batch_equals_per_row_spec_layers(tmp_path, monkeypatch, with_comp):
    """The pilot has NO comp_wkv: spec_batch must work (and equal the per-row path) with comp None too."""
    import exl3_mlx.prefix.layers as PL
    calls = []

    def stub(W, hs, pres, states, engram_rows=None):  # per-row deterministic, writes the state like layer 20
        calls.append(len(hs))
        outs, ps = [], []
        for h, p, st in zip(hs, pres, states):
            n = h.shape[0]
            x = mx.broadcast_to(h[:, 0, :1].astype(mx.float32) * 0.5, (n, 128)).astype(mx.bfloat16)
            if hasattr(W, "comp_wkv"):
                W.comp_wkv(x)
            st["shared_kv"] = mx.ones((n, SD.CFG["head_dim"]), dtype=mx.bfloat16) * float(n)
            st["index_keys"] = mx.ones((n, SD.CFG["index_head_dim"]), dtype=mx.bfloat16)
            st["selected"] = mx.zeros((n, 4), dtype=mx.int32)
            st["candidates"] = mx.ones((n, 2), dtype=mx.uint8)
            outs.append(h * 2 + 1)
            ps.append(p * 3)
        return outs, ps, [None] * len(hs)
    monkeypatch.setattr(PL, "prefix_layer_group", stub)

    class _Comp:
        def __init__(self):
            self.comp_wkv = block.STQ(mx.full((128, 128), 0.01, dtype=mx.float16), mx.ones(128), mx.ones(128))
            self.ratio = 1

    m = SD._bare_model()
    m.spec_weights = {20: _Comp()}
    d1, d2 = SD._entry(tmp_path, 10), SD._entry(tmp_path, 12)
    rows = [{"entry": d1, "input_ids": list(range(10))}, {"entry": d2, "input_ids": list(range(12))}]
    comp = (mx.full((128, 2), 0.01), mx.full((2, 128), 0.5), 2.0) if with_comp else None
    block.set_lora_round("sushi")
    a = m._load_rows(rows, comp)
    assert calls == [1, 1]
    m.fast_spec_batch = True
    b = m._load_rows(rows, comp)
    assert calls == [1, 1, 2]  # one group call for the whole sub-batch
    for x, y in zip(a[0] + a[1], b[0] + b[1]):
        assert mx.array_equal(x, y).item()
    assert set(a[2]) == set(b[2]) and ("comp_x" in b[2]) == with_comp
    for k in a[2]:
        assert all(mx.array_equal(x, y).item() for x, y in zip(a[2][k], b[2][k])), k


def test_step_grads_rpp_fold_is_row_order_and_rpp4_identical():
    class M:
        def __init__(self):
            self.calls = []

        def rows_grads(self, rows, lora, scale, fns):
            self.calls.append(len(rows))
            out = []
            for r in rows:
                g = {21: {"wq_a": (mx.array(np.full((2, 1), r["v"], np.float32)), mx.array(np.full((1, 2), 0.1, np.float32))),
                          "wo_b": (mx.array(np.full((2, 1), 1e-8, np.float32)), mx.array(np.full((1, 2), r["v"], np.float32)))}}
                out.append((g, {"route_flips_recompute": 0, "logp": np.full(3, -r["v"], np.float32)}))
            return out
    rows = [{"i": i, "v": v, "mask": np.ones(3, bool)} for i, v in enumerate((1e8, 1.0, -1e8, 3e-3))]
    fns = [B.sft_diff_scale(r["mask"]) for r in rows]
    seen = []
    m2, m4 = M(), M()
    a2 = B.step_grads(m2, rows, fns, None, 2.0, 2, row_hook=lambda i, r, gt, info: seen.append(i))
    a4 = B.step_grads(m4, rows, fns, None, 2.0, 4)
    assert m2.calls == [2, 2] and m4.calls == [4] and seen == [0, 1, 2, 3]
    assert all(np.array_equal(a2[0][k], a4[0][k]) for k in a2[0]) and a2[1:] == a4[1:]
    k = "blocks.21.attn.linears.wq_a.lora_a"
    want = np.float32(np.float32(np.float32(1e8) + np.float32(1.0)) + np.float32(-1e8)) + np.float32(3e-3)
    assert a2[0][k][0, 0] == want  # ((g0 + g1) + g2) + g3 in fp32


# ------------------------------------------------------------------------------------------------ main() (FakeB20, RT)
def _rt_main(tmp_path, monkeypatch, name, extra):
    SD._patch(monkeypatch)
    d = tmp_path / f"d-{name}"
    d.mkdir()
    out = tmp_path / name
    argv = RT._rt_setup(d)
    B.main(argv + ["--out", str(out), "--smoke", "--max-steps", "3"] + extra)
    return out, argv


def _steps(out):
    return [{k: e[k] for k in ("loss", "grad_norm", "tokens", "masked_tokens")} for e in SD._log(out) if e["event"] == "step"]


def test_main_rt_fast_flags_identical_and_default_run_json_unchanged(tmp_path, monkeypatch):
    applied = []
    real_apply = B.apply_fast

    def spy(on, model):
        applied.append(dict(on))
        rpp = real_apply(on, model)
        applied.append(dict(block.FAST))
        return rpp
    monkeypatch.setattr(B, "apply_fast", spy)
    o0, argv0 = _rt_main(tmp_path, monkeypatch, "off", [])
    o1, _ = _rt_main(tmp_path, monkeypatch, "on", ["--fast-rpp", "4", "--fast-prefetch", "4", "--fast-lazy-decode",
                                                 "--fast-expert-f32", "--fast-spec-batch", "--fast-compile",
                                                 "--fast-expert-cache-gb", "24"])
    assert block.FAST == block.FAST_DEFAULTS and block.LORA_ROUND[0] == "trainer"  # main() restores the switches
    r0, r1 = (json.loads((o / "run.json").read_text()) for o in (o0, o1))
    a0 = B.parse_args(argv0 + ["--out", "x"])
    assert set(r0["args"]) == set(vars(a0)) - set(B.FAST_ARGS) - {"lora_round"}  # the original run.json keys
    assert "fast" not in r0 and "lora_round" not in r0
    assert r1["fast"] == {"fast_rpp": 4, "fast_prefetch": 4, "fast_lazy_decode": True, "fast_expert_f32": True,
                          "fast_spec_batch": True, "fast_compile": True, "fast_expert_cache_gb": 24.0}
    assert applied[0]["fast_rpp"] == 4 and applied[1]["prefetch"] == 4 and applied[1]["expert_cache_gb"] == 24.0
    s0, s1 = _steps(o0), _steps(o1)
    assert s0 == s1 and len(s0) == 3
    t0 = T.load_tensors(o0 / "ckpt" / "step-000003" / "adapter" / "adapter.safetensors")
    t1 = T.load_tensors(o1 / "ckpt" / "step-000003" / "adapter" / "adapter.safetensors")
    assert set(t0) == set(t1) and all(np.array_equal(t0[k], t1[k]) for k in t0)


def test_main_rt_lora_round_recorded_and_resume_refuses_another_mode(tmp_path, monkeypatch):
    seen = []
    real = block.set_lora_round
    monkeypatch.setattr(block, "set_lora_round", lambda mode="trainer": seen.append(mode) or real(mode))
    o, argv = _rt_main(tmp_path, monkeypatch, "sushi", ["--lora-round", "sushi"])
    assert seen[0] == "sushi" and seen[-1] == "trainer" and block.LORA_ROUND[0] == "trainer"
    run = json.loads((o / "run.json").read_text())
    assert run["lora_round"] == "sushi" and run["args"]["lora_round"] == "sushi"
    st = json.loads((o / "ckpt" / "step-000003" / "state.json").read_text())
    assert st["lora_round"] == "sushi"
    SD._patch(monkeypatch)
    with pytest.raises(SystemExit, match="lora-round trainer != the original run's sushi"):
        B.main(argv + ["--out", str(tmp_path / "r"), "--resume", str(o / "ckpt" / "step-000003"), "--resume-run", str(o)])
    off, _ = _rt_main(tmp_path, monkeypatch, "trainer", [])
    with pytest.raises(SystemExit, match="lora-round sushi != the original run's trainer"):
        B.main(argv + ["--out", str(tmp_path / "r2"), "--lora-round", "sushi", "--resume",
                       str(off / "ckpt" / "step-000003"), "--resume-run", str(off)])


def test_main_refuses_bad_rpp(tmp_path, monkeypatch):
    SD._patch(monkeypatch)
    with pytest.raises(SystemExit):
        B.main(RT._rt_setup(tmp_path) + ["--out", str(tmp_path / "x"), "--smoke", "--max-steps", "1", "--fast-rpp", "3"])


# ------------------------------------------------------------------------------------------------ rt_fastpath_check
class _FakePilot(SD.FakeB20):
    """FakeB20 whose grads come back on the adapter's own sites (the pilot's 3), not the 8 B20 sites."""

    def row_grads(self, row, lora, scale, fn):
        sites = tuple(s for s in block.SITES if s in next(iter(lora.values())))
        logp = self.logprob(row, lora, scale)
        P = T.lora_to_tensors(lora)
        _, u = self._feats(row, P)
        cot = np.asarray(fn(-logp), np.float32)
        cu = float(np.dot(cot.astype(np.float64), u.astype(np.float64)))
        g = {k: (-np.float32(scale) * np.float32(cu) * self._v[k]).astype(np.float32) if k.endswith("lora_b")
             else np.zeros(P[k].shape, np.float32) for k in P}
        SD.FakeB20.calls.append(row["role"])
        return T.tensors_to_lora(g, self.layers, sites), {"logp": logp, "nll_sum": float(-logp.sum()), "cot": cot,
                                                           "route_flips_recompute": 0}


def _tool_setup(tmp_path, monkeypatch):
    import faulthandler
    SD._patch(monkeypatch)
    monkeypatch.setattr(B.T, "Model", _FakePilot)
    monkeypatch.setattr(FC, "env_info", lambda: {"host": "fake", "device": {"device_name": "fake"}})
    argv = RT._rt_setup(tmp_path)
    a = dict(zip(argv[0::2], argv[1::2]))
    common = ["--pack", a["--pack"], "--entries", a["--entries"], "--data", a["--data"], "--data-sha", a["--data-sha"],
              "--train-bindings", a["--train-bindings"], "--out-dir", str(tmp_path / "out")]
    return common, faulthandler


def test_pilot_lora_synthetic_and_from_file(tmp_path):
    m = SD.FakeB20("p", range(21, 40), 20, (20,))
    a = FC.parse(["run", "--variant", "off_a", "--pack", "p", "--entries", "e", "--data", "d", "--data-sha", "s",
                  "--train-bindings", "b", "--out-dir", "o"])
    lora, sites, info = FC.pilot_lora(B, m, a)
    tens = T.lora_to_tensors(lora)
    assert sites == PILOT_SITES and info["synthetic"] and len(tens) == 19 * 3 * 2
    assert all(v.shape[1 if k.endswith("lora_a") else 0] == 16 for k, v in tens.items())
    assert all(np.any(v) for k, v in tens.items() if k.endswith("lora_b")) and not any(".shared_experts." in k for k in tens)
    lora2, _, info2 = FC.pilot_lora(B, m, a)
    assert info2["tensors_sha256"] == info["tensors_sha256"]  # deterministic
    T.export_adapter(lora, tmp_path / "ad", rank=16, alpha=32.0, base_identity={"fake": True})
    a.adapter = str(tmp_path / "ad")
    lora3, _, info3 = FC.pilot_lora(B, m, a)
    t3 = T.lora_to_tensors(lora3)
    assert not info3["synthetic"] and all(np.array_equal(t3[k], tens[k]) for k in tens)
    a.rank = 8
    with pytest.raises(SystemExit):
        FC.pilot_lora(B, m, a)


def test_rt_fastpath_cmd_run_end_to_end_on_the_fake(tmp_path, monkeypatch):
    common, fh = _tool_setup(tmp_path, monkeypatch)
    ref = ["--ref-dir", str(tmp_path / "out" / "off_a")]
    try:
        assert FC.main(["run", "--variant", "off_a"] + common) == 0
        assert FC.main(["run", "--variant", "off_b"] + ref + common) == 0
        assert FC.main(["run", "--variant", "combined"] + ref + common) == 0
        assert FC.main(["run", "--variant", "trainer_round", "--lora-round", "trainer"] + ref + common) == 0
        with pytest.raises(SystemExit):  # never overwritten
            FC.main(["run", "--variant", "combined"] + common)
    finally:
        fh.cancel_dump_traceback_later()
    assert block.FAST == block.FAST_DEFAULTS and block.LORA_ROUND[0] == "trainer"
    r = json.loads((tmp_path / "out" / "combined" / "result.json").read_text())
    rec = r["record"]
    assert rec["vs_ref"]["byte_identical"] and rec["rpp"] == 4 and rec["flags"] == FC.COMBINED
    assert rec["lora_round"] == "sushi" and r["setup"]["sites"] == list(PILOT_SITES) and not r["setup"]["comp_wkv"]
    assert r["setup"]["rank"] == 16 and r["setup"]["alpha"] == 32.0 and len(r["setup"]["row_ids"]) == 4
    tr = json.loads((tmp_path / "out" / "trainer_round" / "result.json").read_text())["record"]
    assert tr["lora_round"] == "trainer" and not tr["vs_ref"]["same_lora_round"] and not tr["vs_ref"]["byte_identical"]
    out = tmp_path / "RT_FASTPATH"
    assert FC.main(["compare", "--results", str(tmp_path / "out"), "--marker", str(out)]) == 0
    txt = out.read_text()
    assert txt.startswith("RT_FASTPATH") and "combined      PASS" in txt and "verdict: PASS" in txt and "trainer_round" in txt


def test_rt_fastpath_verdicts(tmp_path):
    def rec(name, t, ident, same=True, rnd="sushi"):
        d = tmp_path / name
        d.mkdir(exist_ok=True)
        r = {"variant": name, "t_step_s": t, "peak_gb": 1.0, "acc_nonfinite": 0, "flags": {}, "lora_round": rnd,
             "vs_ref": {"byte_identical": ident, "same_lora_round": same, "max_rel_l2": 0.0 if ident else 1e-3,
                        "worst_tensor": "k", "max_abs_dloss": 0.0, "max_rel_dloss": 0.0, "routes_equal": True,
                        "n_tensors_differing": 0, "n_tensors": 9}}
        (d / "result.json").write_text(json.dumps({"record": r}))
    rec("off_a", 100.0, True)
    rec("off_b", 90.0, True)
    rec("combined", 60.0, False)
    d = {p.name: p for p in tmp_path.iterdir()}
    text, v = FC.marker_text(d)
    assert not v["ok"] and v["items"]["combined"]["verdict"] == "FAIL" and "NOT PASSED" in text
    rec("combined", 60.0, True)  # rewritten in place
    text, v = FC.marker_text({p.name: p for p in tmp_path.iterdir()})
    assert v["ok"] and v["items"]["combined"]["verdict"] == "PASS" and abs(v["items"]["combined"]["speedup"] - 1.5) < 1e-9
    rec("rpp4", 80.0, True, same=False, rnd="trainer")
    text, v = FC.marker_text({p.name: p for p in tmp_path.iterdir()})
    assert v["items"]["rpp4"]["verdict"].startswith("FAIL (reference has another")


@pytest.mark.parametrize("mode", ["abort", "deadline"])
def test_guard_exits_by_itself(tmp_path, mode):
    import subprocess
    ab = tmp_path / "ABORT"
    if mode == "abort":
        ab.write_text("x")
    code = (f"import sys, time; sys.path.insert(0, {str(Path(FC.__file__).parent)!r}); import rt_fastpath_check as FC; "
            f"FC.Guard({str(tmp_path)!r}, {30 if mode == 'abort' else 1}, {str(ab)!r}); time.sleep(20)")
    t0 = time.time()
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=60)
    assert time.time() - t0 < 15
    if mode == "abort":
        assert p.returncode == 75 and (tmp_path / "ABORTED").exists()
    else:
        assert p.returncode != 0 and b"Timeout" in p.stderr
