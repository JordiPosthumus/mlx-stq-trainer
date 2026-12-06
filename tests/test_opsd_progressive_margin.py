"""Tests for On-Policy Self-Distillation (OPSD) + Dual Progressive Margin chunked-head loss."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import loop as LP
from test_v4_open_channel import _stem_model


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def test_opsd_progressive_margin_matches_unchunked_autodiff_and_margins():
    m = _stem_model(core=(22, 23), passes=3, coda_lora_layers=1, b_init_scale=8.0, fp32=True)
    rng = np.random.default_rng(123)
    seq, hc, d = 24, m.cfg["hc_mult"], m.cfg["hidden_size"]
    h_t = mx.array(rng.standard_normal((seq, hc, d)).astype(np.float32))
    pre_t = mx.array(rng.standard_normal((seq, hc)).astype(np.float32))
    # Privileged teacher hidden state (sharper / shifted)
    h_priv = h_t * 1.4 + mx.array((0.2 * rng.standard_normal((seq, hc, d))).astype(np.float32))
    pre_priv = pre_t
    positions = np.arange(6, 22, dtype=np.int32)
    k = 16
    idx, lp, _ = LP.teacher_topk(m, h_priv, pre_priv, positions, k=k, chunk=5)

    # Detached d=1 and T-1 reference KLs
    h_d1 = h_t * 0.6
    h_prev = h_t * 0.85
    ref_kl = LP.token_kl_to_teacher(m, h_d1, pre_t, positions, idx, lp, chunk=5)
    prev_kl = LP.token_kl_to_teacher(m, h_prev, pre_t, positions, idx, lp, chunk=5)
    # Active-mask chunk skipping matches bit-for-bit on active positions
    am = np.zeros(len(positions), dtype=bool)
    am[0:3] = True
    am[12:15] = True
    ref_kl_masked = LP.token_kl_to_teacher(m, h_d1, pre_t, positions, idx, lp, chunk=4, active_mask=am)
    assert np.array_equal(ref_kl[am], ref_kl_masked[am])

    # Self-match gives ~0 KL
    self_kl = LP.token_kl_to_teacher(m, h_priv, pre_priv, positions, idx, lp, chunk=5)
    assert float(np.max(self_kl)) < 1e-4

    weights = np.full(len(positions), 1.0 / len(positions), np.float32)
    prog = {"w_d1": 0.8, "w_prev": 0.4, "ref_kl": ref_kl, "prev_kl": prev_kl, "m_d1": 0.05, "m_prev": 0.025}
    dh, dpre, info = LP.head_opsd_kl(m, h_t, pre_t, positions, idx, lp, weights=weights, prog=prog, chunk=5)

    # Reference unchunked autodiff
    def ref_loss(h_in, pre_in):
        hid = LP.final_collapse(h_in, pre_in, m.norm, m.cfg["rms_norm_eps"])
        lg = LP._logits(hid[mx.array(positions)], m.head)
        lse = mx.logsumexp(lg, axis=-1)
        kl_v = LP._sparse_kl_vec(lg, lse, idx, lp)
        w = mx.array(weights)
        r1 = mx.array(ref_kl)
        r2 = mx.array(prev_kl)
        min_r1 = max(0.05, 0.05 + 0.02)
        min_r2 = max(0.04, 0.025 + 0.02)
        h1 = mx.where(r1 > min_r1, mx.maximum(kl_v - r1 + 0.05, 0.0), 0.0)
        h2 = mx.where(r2 > min_r2, mx.maximum(kl_v - r2 + 0.025, 0.0), 0.0)
        return mx.sum(w * kl_v) + 0.8 * mx.sum(w * h1) + 0.4 * mx.sum(w * h2)

    val, (dh_ref, dpre_ref) = mx.value_and_grad(ref_loss, argnums=(0, 1))(h_t, pre_t)
    mx.eval(val, dh_ref, dpre_ref)
    assert info["kl_sum"] + info["prog_sum"] == pytest.approx(float(val.item()), rel=1e-5, abs=1e-6)
    assert float(mx.max(mx.abs(dh - dh_ref)).item()) < 1e-4
    assert float(mx.max(mx.abs(dpre - dpre_ref)).item()) < 1e-4

    # Empty positions edge case returns exact zeros
    dh0, dp0, i0 = LP.head_opsd_kl(m, h_t, pre_t, np.zeros(0, np.int32), idx[:0], lp[:0])
    assert i0["n"] == 0 and float(mx.max(mx.abs(dh0)).item()) == 0.0 and float(mx.max(mx.abs(dp0)).item()) == 0.0


def test_opsd_input_validation_and_bf16_duplicate_positions():
    m = _stem_model(core=(22, 23), passes=2, coda_lora_layers=1, b_init_scale=8.0, fp32=True)
    rng = np.random.default_rng(7)
    seq, hc, d = 12, m.cfg["hc_mult"], m.cfg["hidden_size"]
    h_t = mx.array(rng.standard_normal((seq, hc, d)).astype(np.float32))
    pre_t = mx.array(rng.standard_normal((seq, hc)).astype(np.float32))
    pos = np.array([2, 5, 7], dtype=np.int32)
    idx, lp, _ = LP.teacher_topk(m, h_t * 1.2, pre_t, pos, k=8, chunk=4)

    # Out-of-bounds / negative positions raise IndexError
    with pytest.raises(IndexError):
        LP.token_kl_to_teacher(m, h_t, pre_t, np.array([-1, 2, 5], np.int32), idx, lp)
    with pytest.raises(IndexError):
        LP.head_opsd_kl(m, h_t, pre_t, np.array([2, 5, seq], np.int32), idx, lp)

    # Shape mismatches & invalid weights raise ValueError
    with pytest.raises(ValueError):
        LP.token_kl_to_teacher(m, h_t, pre_t, pos, idx[:2], lp[:2])
    with pytest.raises(ValueError):
        LP.token_kl_to_teacher(m, h_t, pre_t, pos, idx, lp, active_mask=np.ones(2, bool))
    with pytest.raises(ValueError):
        LP.head_opsd_kl(m, h_t, pre_t, pos, idx[:2], lp[:2])
    with pytest.raises(ValueError):
        LP.head_opsd_kl(m, h_t, pre_t, pos, idx, lp, weights=np.array([0.5, -0.1, 0.6], np.float32))
    with pytest.raises(ValueError):
        LP.head_opsd_kl(m, h_t, pre_t, pos, idx, lp, weights=np.array([0.5, np.nan, 0.5], np.float32))
    with pytest.raises(ValueError):
        LP.head_opsd_kl(m, h_t, pre_t, pos, idx, lp, prog={"w_d1": 0.5, "ref_kl": np.ones(2, np.float32)})

    # Duplicate positions in bfloat16 accumulate cleanly in fp32 without precision loss
    dup_pos = np.array([4, 4, 4, 4], dtype=np.int32)
    idx_dup = mx.repeat(idx[:1], 4, axis=0)
    lp_dup = mx.repeat(lp[:1], 4, axis=0)
    h_bf16 = h_t.astype(mx.bfloat16)
    pre_bf16 = pre_t.astype(mx.bfloat16)
    dh_dup, _, _ = LP.head_opsd_kl(m, h_bf16, pre_bf16, dup_pos, idx_dup, lp_dup, weights=np.full(4, 0.25, np.float32))
    dh_one, _, _ = LP.head_opsd_kl(m, h_bf16, pre_bf16, np.array([4], np.int32), idx[:1], lp[:1], weights=np.array([1.0], np.float32))
    mx.eval(dh_dup, dh_one)
    assert float(mx.max(mx.abs(dh_dup.astype(mx.float32) - dh_one.astype(mx.float32))).item()) < 1e-2
