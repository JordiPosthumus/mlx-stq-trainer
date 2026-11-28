"""mlx_b20_validate.py metrics and cpu_noise_control.py perturbation (numpy only, CPU).

2026-11-27 GPU-producer investigation: the boundary-20 state's token 0 (BOS) has ~250x the median token norm, so the
whole-row relative L2 is the BOS error on short rows and rises with row length at a CONSTANT per-token error (what
made "2.6% at 0.8k -> 9.8% at 10.4k" look like a long-context bug); the per-token metrics must not."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "prefix" / "b20" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V = _load("mlx_b20_validate")
NC = _load("cpu_noise_control")


def _row(S, tok_err, bos_err=1e-3, bos_scale=250.0, seed=0):
    rng = np.random.default_rng(seed)
    ref = rng.standard_normal((S, 4, 64)).astype(np.float32)
    ref[0] *= bos_scale
    noise = rng.standard_normal(ref.shape).astype(np.float32)
    noise /= np.linalg.norm(noise.reshape(S, -1), axis=1)[:, None, None]
    err = np.full(S, tok_err, np.float32)
    err[0] = bos_err
    x = ref + noise * (err * np.linalg.norm(ref.reshape(S, -1), axis=1))[:, None, None]
    pre = rng.random((S, 4)).astype(np.float32)
    return x, ref, pre


def test_whole_row_rel_l2_grows_with_length_per_token_error_does_not():
    short = V.state_metrics(*_row(600, 0.10)[:2], np.zeros((600, 4)), np.zeros((600, 4)))
    long = V.state_metrics(*_row(10000, 0.10)[:2], np.zeros((10000, 4)), np.zeros((10000, 4)))
    assert short["h_rel_l2"] < 0.03 and long["h_rel_l2"] > 1.5 * short["h_rel_l2"]  # the length artifact
    for m in (short, long):
        assert m["bos_rel"] == pytest.approx(1e-3, rel=1e-3)
        assert m["tok_rel_median"] == pytest.approx(0.10, rel=1e-3)
        assert m["h_rel_l2_excl_bos"] == pytest.approx(0.10, rel=1e-3)
        assert all(q[0] == pytest.approx(0.10, rel=1e-3) for q in m["tok_rel_median_p90_by_quarter"])
        assert len(m["tok_rel_median_p90_by_quarter"]) == 4
    assert short["bos_norm_share"] > long["bos_norm_share"] > 0.5


def test_state_metrics_exact_copy_is_zero():
    x, ref, pre = _row(50, 0.0, bos_err=0.0)
    m = V.state_metrics(ref.copy(), ref, pre, pre.copy())
    assert m["h_rel_l2"] == 0 and m["tok_rel_median"] == 0 and m["h_bit_equal_frac"] == 1 and m["pre_max_abs"] == 0


def test_token_sums_chunking_matches_direct():
    x, ref, _ = _row(1100, 0.05)
    d2, n2 = V.token_sums(x, ref, chunk=97)
    assert np.allclose(d2, ((x.astype(np.float64) - ref) ** 2).reshape(1100, -1).sum(-1))
    assert np.allclose(n2, (ref.astype(np.float64) ** 2).reshape(1100, -1).sum(-1))


def test_dlogp_metrics_and_pooled():
    ref = -np.linspace(0.1, 3.0, 400)
    lp = ref.copy()
    lp[-100:] -= 0.2  # the last quarter worse by 0.2 nats
    m = V.dlogp_metrics(lp, ref)
    assert m["nll_diff"] == pytest.approx(0.05)
    assert m["mean_abs_dlogp_by_quarter"] == pytest.approx([0, 0, 0, 0.2])
    p = V.pooled({"a": m, "b": dict(m, nll_diff=-0.05)}, [np.abs(lp - ref)] * 2)
    assert p["mean_abs_nll_diff"] == pytest.approx(0.05) and p["mean_nll_diff"] == pytest.approx(0.0)


def test_bf16_to_f32_exact():
    vals = np.array([1.0, -2.5, 3.140625, 0.0], np.float32)
    bits = (vals.view(np.uint32) >> 16).astype(np.uint16)
    assert np.array_equal(V.bf16_to_f32(bits), vals)


def test_stock_loop_spec_builds_and_one_pass_spec_is_refused():
    LP = pytest.importorskip("exl3_mlx.loop")
    spec = V.stock_loop_spec(LP)
    spec.check(range(21, 40))  # a valid trained spec; the validator then sets LoopModel.passes = 1
    with pytest.raises(ValueError, match="at least 2 passes"):
        LP.LoopSpec(24, 32, passes=1, lora_mode="stem").check(range(21, 40))  # what the first version built


def test_noise_control_perturbs_one_ulp_on_frac_deterministically():
    rng = np.random.default_rng(1)
    vals = (rng.standard_normal((2, 300, 4, 64)) * 3).astype(np.float32)
    bits = (vals.view(np.uint32) >> 16).astype(np.uint16)
    out = NC.perturb_bits(bits, 0.2, NC.row_seed(0, "lp000002"))
    again = NC.perturb_bits(bits, 0.2, NC.row_seed(0, "lp000002"))
    other = NC.perturb_bits(bits, 0.2, NC.row_seed(0, "lp000012"))
    assert out.dtype == np.uint16 and np.array_equal(out, again) and not np.array_equal(out, other)
    d = out.view(np.int16).astype(np.int32) - bits.view(np.int16).astype(np.int32)
    assert set(np.unique(d)) <= {-1, 0, 1}
    assert abs(np.mean(d != 0) - 0.2) < 0.01
    a, b = V.bf16_to_f32(bits), V.bf16_to_f32(out)
    nz = a != 0
    assert np.all(np.abs(b[nz] - a[nz]) <= np.abs(a[nz]) * 2.0 ** -7)  # one bf16 ulp
    assert np.array_equal(bits, (vals.view(np.uint32) >> 16).astype(np.uint16))  # input untouched


def test_noise_control_leaves_zeros_and_nonfinite_alone():
    special = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0], np.uint16)  # +0, -0, +inf, -inf, nan
    bits = np.tile(special, 400)
    out = NC.perturb_bits(bits, 1.0, 7)
    assert np.array_equal(out, bits)
