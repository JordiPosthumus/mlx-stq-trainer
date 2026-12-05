"""Unit, finite-difference VJP, 3-group clip, freeze_lora_steps, warmstart, and exporter tests for v4 Open-Channel."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import loop_sft as S  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
import loop_export_sushi as EXP  # noqa: E402
from test_block_synthetic import CFG, D, NEXP, TOPK, SynthW, _inputs  # noqa: E402

LAYERS = (21, 22, 23, 24)
V = 96


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _fix_routes(W, s_max=64):
    t = np.arange(s_max)[:, None]
    fixed = mx.array(((t * 3 + np.arange(TOPK)[None, :] * 2 + W.seed) % NEXP).astype(np.int32))
    W.gate.select = lambda scores: fixed[: scores.shape[0]]


def _stem_model(
    core=(22, 23),
    passes=3,
    coda_lora_layers=None,
    b_init_scale=0.0,
    delta_rms_match=False,
    fp32=False,
    fixed_routes=False,
):
    weights = {}
    for i, L in enumerate(LAYERS):
        W = SynthW(seed=20 + i)
        W.seed = i
        if fixed_routes:
            _fix_routes(W)
        weights[L] = W
    g = np.random.default_rng(123)
    head = mx.array((0.05 * g.standard_normal((V, D))).astype(np.float32))
    if not fp32:
        head = head.astype(mx.bfloat16)
    norm = mx.ones(D)

    def load_row(entry, n, comp=None):
        h, pre, st, _, _ = _inputs(int(entry), s=n)
        if fp32:
            h = h.astype(mx.float32)
            st = dict(st, shared_kv=[st["shared_kv"][0].astype(mx.float32)])
        return h, pre, st

    spec = LP.LoopSpec(
        core[0],
        core[1],
        passes=passes,
        lora_mode="stem",
        entry_rank=8,
        seed=11,
        lora_rank=4,
        coda_lora_layers=coda_lora_layers,
        b_init_scale=b_init_scale,
        delta_rms_match=delta_rms_match,
    )
    m = LP.LoopModel.from_parts(
        spec, cfg={**CFG, "hidden_size": D}, layers=LAYERS, weights=weights, head=head, norm=norm, load_row=load_row
    )
    m.stop_id = 3
    m.eos_id = 1
    m.set_loop(m.new_loop())
    return m


def _rows(n=3, s=(24, 20, 18)):
    g = np.random.default_rng(7)
    return [
        {
            "entry": 200 + i,
            "input_ids": [int(x) for x in g.integers(2, V, s[i] + 1)],
            "loss_start": 4,
            "kind": "sup",
            "mode": "think",
            "think_end": 10,
            "think_tokens": 6,
        }
        for i in range(n)
    ]


@pytest.mark.parametrize("force_carry", [False, True])
@pytest.mark.parametrize("delta_rms_match", [False, True])
def test_entry_vjp_finite_differences(force_carry, delta_rms_match):
    rng = np.random.default_rng(42)
    S_len, hc, dim, r = 7, 4, 16, 6
    anchor = mx.array((20.0 * rng.standard_normal((S_len, hc, dim))).astype(np.float32))
    s_prev = mx.array((22.0 * rng.standard_normal((S_len, hc, dim))).astype(np.float32))
    d_out = mx.array((rng.standard_normal((S_len, hc, dim)) / (S_len * hc * dim)).astype(np.float32))
    e = {
        "gs": mx.array((0.3 * rng.standard_normal((hc, dim))).astype(np.float32)),
        "gm": mx.array((0.25 * rng.standard_normal((hc, dim))).astype(np.float32)),
        "a": mx.array((rng.standard_normal((2 * dim, r)) / math.sqrt(2 * dim)).astype(np.float32)),
        "b": mx.array((rng.standard_normal((r, dim)) * (8.0 / math.sqrt(r))).astype(np.float32)),
    }
    da, ds, gp = LP.entry_vjp(anchor, s_prev, e, d_out, chunk=3, force_carry=force_carry, delta_rms_match=delta_rms_match)

    def scalar_loss(anc_, sp_, gs_, gm_, A_, B_):
        out = LP.entry_apply(anc_, sp_, gs_, gm_, A_, B_, force_carry=force_carry, delta_rms_match=delta_rms_match)
        return float(mx.sum(out * d_out).item())

    if force_carry:
        assert np.all(np.asarray(gp["gs"]) == 0.0)
        # Verify x = s_hat + gm_term (gs ignored when force_carry=True, even if gs=0!)
        e_zero_gs = dict(e, gs=mx.zeros_like(e["gs"]), gm=mx.zeros_like(e["gm"]))
        out_fc = LP.entry_forward(anchor, s_prev, e_zero_gs, zero=True, force_carry=True, delta_rms_match=delta_rms_match)
        assert not np.allclose(np.asarray(out_fc), np.asarray(anchor))

    eps = 1e-3
    for name, analytic in (("gs", gp["gs"]), ("gm", gp["gm"]), ("a", gp["a"]), ("b", gp["b"])):
        arr = np.array(e[name], np.float32)
        ana = np.array(analytic, np.float32)
        for idx in ((0, 0), (arr.shape[0] // 2, arr.shape[1] // 2), (-1, -1)):
            p_plus, p_minus = arr.copy(), arr.copy()
            p_plus[idx] += eps
            p_minus[idx] -= eps
            kw_p = {k: (mx.array(p_plus) if k == name else e[k]) for k in LP.ENTRY_NAMES}
            kw_m = {k: (mx.array(p_minus) if k == name else e[k]) for k in LP.ENTRY_NAMES}
            fd = (
                scalar_loss(anchor, s_prev, kw_p["gs"], kw_p["gm"], kw_p["a"], kw_p["b"])
                - scalar_loss(anchor, s_prev, kw_m["gs"], kw_m["gm"], kw_m["a"], kw_m["b"])
            ) / (2 * eps)
            assert abs(ana[idx] - fd) < 2e-3, f"{name}[{idx}] force_carry={force_carry} drm={delta_rms_match}: {ana[idx]} vs {fd}"

    # Also verify ds (cross-pass gradient into s_prev) is non-zero and matches FD!
    sp_np = np.array(s_prev, np.float32)
    ds_np = np.array(ds, np.float32)
    for idx in ((0, 0, 0), (3, 2, 5)):
        p_plus, p_minus = sp_np.copy(), sp_np.copy()
        p_plus[idx] += eps
        p_minus[idx] -= eps
        fd = (
            scalar_loss(anchor, mx.array(p_plus), e["gs"], e["gm"], e["a"], e["b"])
            - scalar_loss(anchor, mx.array(p_minus), e["gs"], e["gm"], e["a"], e["b"])
        ) / (2 * eps)
        assert abs(ds_np[idx] - fd) < 2e-3


def test_sushi_compat_b_init_stream_scale():
    m = _stem_model(core=(22, 23), passes=3, coda_lora_layers=1, b_init_scale=8.0)
    # Coda is (23, 24); coda_lora_layers=1 -> only layer 23 has coda_lora, layer 24 stays frozen!
    assert m.coda == (23, 24)
    assert sorted(m.loop["coda_lora"]) == [23]
    # Check stream-matched delta RMS ~ 8.0 when ns, na have unit RMS
    rng = np.random.default_rng(0)
    ns = mx.array(rng.standard_normal((64, 4, D)).astype(np.float32))
    na = mx.array(rng.standard_normal((64, 4, D)).astype(np.float32))
    ns = ns / mx.sqrt(mx.mean(ns * ns, axis=-1, keepdims=True))
    na = na / mx.sqrt(mx.mean(na * na, axis=-1, keepdims=True))
    e1 = m.loop["entry"][1]
    delta = (mx.concatenate([ns, na], axis=-1) @ e1["a"]) @ e1["b"]
    rms = float(mx.sqrt(mx.mean(delta * delta)).item())
    assert 5.0 < rms < 11.5, f"expected stream-matched delta RMS ~ 8.0, got {rms}"
    # And step-0 identity still holds bitwise because gs == gm == 0!
    rows = _rows(2)
    none = {L: {} for L in m.layers}
    stock = T.Model.logprobs_batched(m, rows, none, 2.0)
    for depth in (1, 2, 3):
        m.passes = depth
        got = m.logprobs_batched(rows, none, 2.0)
        assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(got, stock))


def test_three_group_clip_isolation():
    """Spiking entry.a/b or LoRA grads by 10,000x must NOT throttle gate_scalar (gs, gm) updates."""
    params = {
        "loop.entry.p1.gs": np.zeros((4, 8), np.float32),
        "loop.entry.p1.gm": np.zeros((4, 8), np.float32),
        "loop.entry.p1.a": np.zeros((16, 4), np.float32),
        "loop.entry.p1.b": np.zeros((4, 8), np.float32),
        "loop.core.blocks.22.attn.linears.wq_a.lora_a": np.ones((8, 4), np.float32),
        "loop.core.blocks.22.attn.linears.wq_a.lora_b": np.zeros((4, 8), np.float32),
    }
    grads_mild = {k: np.full_like(v, 0.05) for k, v in params.items()}
    grads_spike = dict(grads_mild)
    grads_spike["loop.entry.p1.a"] = np.full_like(params["loop.entry.p1.a"], 5000.0)
    grads_spike["loop.core.blocks.22.attn.linears.wq_a.lora_b"] = np.full_like(
        params["loop.core.blocks.22.attn.linears.wq_a.lora_b"], 5000.0
    )

    cfg = S.SFTConfig(lr=1.5e-4, gate_lr_mult=15.0, lora_lr=3e-5, wd=0.01, clip=1.0)
    lr_of, wd_of = S.lr_groups(cfg, 1.0, 1.0)
    assert math.isclose(lr_of("loop.entry.p1.gs"), 1.5e-4 * 15.0)
    assert math.isclose(lr_of("loop.entry.p1.gm"), 1.5e-4)
    assert wd_of("loop.entry.p1.gs") == 0.0 and wd_of("loop.entry.p1.gm") == 0.0
    assert wd_of("loop.entry.p1.a") == 0.01
    new1, _, _ = LP.clip_and_adam_groups(
        params, grads_mild, 1, T.new_opt(params), lr_of=lr_of, group_of=S.param_group_of, wd_of=wd_of, clip=1.0
    )
    new2, _, _ = LP.clip_and_adam_groups(
        params, grads_spike, 1, T.new_opt(params), lr_of=lr_of, group_of=S.param_group_of, wd_of=wd_of, clip=1.0
    )
    assert np.array_equal(new1["loop.entry.p1.gs"], new2["loop.entry.p1.gs"])
    assert np.array_equal(new1["loop.entry.p1.gm"], new2["loop.entry.p1.gm"])
    # Verify gs moved ~15x farther than gm on identical mild gradients!
    ratio = float(np.abs(new1["loop.entry.p1.gs"]).mean() / np.abs(new1["loop.entry.p1.gm"]).mean())
    assert 14.9 < ratio < 15.1
    # Verify explicit gm_lr_mult scales gate_gm independently of entry_proj and gate_gs!
    cfg_mhc = S.SFTConfig(lr=2.0e-4, gate_lr_mult=25.0, gm_lr_mult=12.0, lora_lr=1.5e-5, wd=0.01, clip=1.0)
    lr_mhc, wd_mhc = S.lr_groups(cfg_mhc, 0.5, 0.25)
    assert math.isclose(lr_mhc("loop.entry.p1.gs"), 2.0e-4 * 25.0 * 0.5)
    assert math.isclose(lr_mhc("loop.entry.p1.gm"), 2.0e-4 * 12.0 * 0.5)
    assert math.isclose(lr_mhc("loop.entry.p1.a"), 2.0e-4 * 0.5)
    assert wd_mhc("loop.entry.p1.gm") == 0.0


def test_freeze_lora_steps_warmstart_anchor_dropout_and_control_t1(tmp_path):
    """End-to-end check of warmstart (dropping trailing coda layer), Phase-A bit-exact LoRA freeze, Phase-B unfreeze +
    anchor_dropout, sushi export roundtrip, and NLL(T=1 control) == NLL(T=2 zero_gates)."""
    # 1. Create a donor "R5-A" checkpoint with all coda layers (23, 24) non-zero
    donor = _stem_model(core=(22, 23), passes=3, coda_lora_layers=None)
    rng = np.random.default_rng(9)
    donor_flat = LP.loop_to_tensors(donor.loop)
    for k in list(donor_flat):
        if k.endswith(".lora_b") or k.endswith(".gs") or k.endswith(".gm"):
            donor_flat[k] = (0.04 * rng.standard_normal(donor_flat[k].shape)).astype(np.float32)
    donor.set_loop(LP.tensors_to_loop(donor_flat, donor.spec))
    donor_ckpt = tmp_path / "donor_ckpt"
    LP.save_loop(donor_ckpt / "loop", donor.spec, donor.loop, training={"step": 300, "cfg": {"scale": 2.0}})
    donor_export = tmp_path / "donor_sushi"
    EXP.export(donor_ckpt, donor_export)

    # 2. Surgical v4 model with coda_lora_layers=1 (keeps L23, drops L24) warm-started from sushi export!
    m = _stem_model(core=(22, 23), passes=3, coda_lora_layers=1, b_init_scale=8.0)
    rows = _rows(3)
    cfg = S.SFTConfig(
        steps=4,
        rows_per_step=2,
        rows_per_pass=2,
        max_train_passes=3,
        lr=2e-4,
        gate_lr_mult=50.0,
        lora_lr=2e-5,
        wd=0.05,  # intentionally large wd to prove frozen LoRA suffers ZERO weight-decay shrinkage in Phase A!
        lam_kl=0.1,
        kl_topk=16,
        lam_stop=0.2,
        guard_eos=True,
        kl_stride=4,
        indep_cursors=True,
        freeze_lora_steps=2,
        anchor_dropout=1.0,
        warmstart_loop=str(donor_export),
    )
    tr = S.LoopSFT(m, rows, [], cfg, tmp_path / "run_v4", log=lambda _r: None)
    assert tr.warmstart_info["loaded_core_layers"] == [22]
    assert tr.warmstart_info["loaded_coda_layers"] == [23]
    assert tr.warmstart_info["skipped_coda_layers"] == [24]
    assert LP.entry_is_zero(m.loop["entry"][1]) and LP.entry_is_zero(m.loop["entry"][2])

    # Snapshot initial warm-started LoRA tensors
    init_tensors = LP.loop_to_tensors(m.loop)
    lora_keys = [k for k in init_tensors if S.param_group_of(k) == "lora"]
    assert any("loop.coda.blocks.23." in k for k in lora_keys)
    assert not any("loop.coda.blocks.24." in k for k in lora_keys)

    # Verify NLL(T=1 control) == NLL(T=2 zero_gates) at Step 0 (with non-zero warm-started LoRAs!)
    nll_ctl = S.val_nll(m, rows[:2], [1], 2.0, control_t1=True)[1]
    nll_g0 = S.val_nll(m, rows[:2], [2], 2.0, zero_gates=True)[2]
    nll_stock = S.val_nll(m, rows[:2], [1], 2.0)[1]
    assert abs(nll_ctl - nll_g0) < 1e-7
    assert abs(nll_ctl - nll_stock) > 1e-4  # warm-started LoRAs change T=1 control vs stock!

    # Phase A (steps 1..2): LoRAs frozen, force_carry must be False, LoRA weights + m/v bit-identical!
    r1 = tr.train_step()
    r2 = tr.train_step()
    assert r1["lora_frozen"] is True and r2["lora_frozen"] is True
    assert r1["force_carry"] is False and r2["force_carry"] is False
    after_phase_a = LP.loop_to_tensors(m.loop)
    for k in lora_keys:
        assert np.array_equal(after_phase_a[k], init_tensors[k]), f"frozen LoRA {k} mutated during Phase A!"
        assert np.all(tr.opt["m"][k] == 0.0) and np.all(tr.opt["v"][k] == 0.0)
    assert after_phase_a["loop.entry.p1.gs"].any() or after_phase_a["loop.entry.p2.gs"].any()

    # Phase B (step 3): LoRAs unfrozen, anchor_dropout=1.0 -> force_carry=True, LoRA weights now move!
    r3 = tr.train_step()
    assert r3["lora_frozen"] is False
    assert r3["force_carry"] is True
    after_phase_b = LP.loop_to_tensors(m.loop)
    assert any(not np.array_equal(after_phase_b[k], init_tensors[k]) for k in lora_keys)

    # Export to sushi format and verify metadata
    ck = tr.save()
    exp_out = tmp_path / "v4_export"
    meta = EXP.export(ck, exp_out)
    assert meta["coda"] == [23]
    assert meta["coda_lora_layers"] == 1
    assert meta["delta_rms_match"] is False


def test_tie_stream_gates_mhc_convex_and_uniform(tmp_path):
    """Verify tie_stream_gates=True keeps gs and gm constant across D per mHC stream [hc, 1] -> [hc, D] and gs >= 0."""
    m = _stem_model(core=(22, 23), passes=3, coda_lora_layers=1, b_init_scale=12.0)
    rows = _rows(2)
    cfg = S.SFTConfig(
        steps=4,
        rows_per_step=2,
        rows_per_pass=2,
        max_train_passes=3,
        t2_prob=0.5,
        ret_frac=0.0,
        lr=2.0e-4,
        gate_lr_mult=25.0,
        gm_lr_mult=12.0,
        lora_lr=1.5e-5,
        lam_kl=0.1,
        kl_topk=16,
        freeze_lora_steps=2,
        anchor_dropout=0.0,
        tie_stream_gates=True,
    )
    tr = S.LoopSFT(m, rows, [], cfg, tmp_path / "run_tied")
    tr.train_step()
    tr.train_step()
    flat = LP.loop_to_tensors(m.loop)
    for q in (1, 2):
        gs = flat[f"loop.entry.p{q}.gs"]
        gm = flat[f"loop.entry.p{q}.gm"]
        assert gs.shape == (4, D) and gm.shape == (4, D)
        assert np.all(gs >= 0.0), f"p{q}.gs went negative under tie_stream_gates: {gs.min()}"
        for c in range(4):
            assert float(np.ptp(gs[c])) == 0.0, f"p{q}.gs stream {c} not tied across D: ptp={np.ptp(gs[c])}"
            assert float(np.ptp(gm[c])) == 0.0, f"p{q}.gm stream {c} not tied across D: ptp={np.ptp(gm[c])}"


def test_v41_warmstart_entry_cot_elision_and_prog_margin(tmp_path):
    """Verify v4.1 features: finite-diff VJP for carry_mask + elide_mask, warmstart_entry + min_gs floor,
    partial_anchor_dropout (gs keeps non-zero grad!), CoT elision, and Dual Progressive Margin."""
    rng = np.random.default_rng(101)
    S_len, hc, r = 12, 4, 8
    anchor = mx.array((rng.standard_normal((S_len, hc, D)) * 10.0).astype(np.float32))
    s_in = mx.array((rng.standard_normal((S_len, hc, D)) * 8.0).astype(np.float32))
    dy = mx.array(rng.standard_normal((S_len, hc, D)).astype(np.float32))
    e = {
        "gs": mx.array((rng.standard_normal((hc, D)) * 0.2).astype(np.float32)),
        "gm": mx.array((rng.standard_normal((hc, D)) * 0.1).astype(np.float32)),
        "a": mx.array((rng.standard_normal((2 * D, r)) * 0.05).astype(np.float32)),
        "b": mx.array((rng.standard_normal((r, D)) * 0.5).astype(np.float32)),
    }
    cm = np.array([1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0], dtype=np.float32)
    em = np.array([0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    da, ds, gp = LP.entry_vjp(anchor, s_in, e, dy, chunk=5, carry_mask=cm, elide_mask=em)
    # gs MUST have non-zero gradient from unmasked tokens (unlike global force_carry=True where dgs==0)!
    assert float(mx.abs(gp["gs"]).max().item()) > 1e-4
    # Finite-difference check on gs[0, 0] and gm[0, 0]
    eps = 1e-3
    for pname in ("gs", "gm"):
        p_np = np.array(e[pname], np.float32)
        p_plus, p_minus = p_np.copy(), p_np.copy()
        p_plus[0, 0] += eps
        p_minus[0, 0] -= eps
        e_p = {**e, pname: mx.array(p_plus)}
        e_m = {**e, pname: mx.array(p_minus)}
        yp = LP.entry_forward(anchor, s_in, e_p, chunk=5, carry_mask=cm, elide_mask=em)
        ym = LP.entry_forward(anchor, s_in, e_m, chunk=5, carry_mask=cm, elide_mask=em)
        fd = float(mx.sum((yp - ym) * dy).item()) / (2 * eps)
        an = float(gp[pname][0, 0].item())
        assert abs(fd - an) < 5e-2 * max(1.0, abs(fd)), f"{pname} fd={fd} vs analytic={an}"

    # Verify warmstart_entry + min_gs + Dual Progressive Margin + CoT elision end-to-end
    donor = _stem_model(core=(22, 23), passes=3, coda_lora_layers=1, b_init_scale=12.0)
    dflat = LP.loop_to_tensors(donor.loop)
    dflat["loop.entry.p1.gm"] = np.full((4, D), 0.012, np.float32)
    dflat["loop.entry.p2.gm"] = np.full((4, D), 0.018, np.float32)
    donor.set_loop(LP.tensors_to_loop(dflat, donor.spec))
    ent_ckpt = tmp_path / "s45_entry"
    LP.save_loop(ent_ckpt / "loop", donor.spec, donor.loop)

    m = _stem_model(core=(22, 23), passes=3, coda_lora_layers=1, b_init_scale=12.0)
    g = np.random.default_rng(19)
    rows = [
        {
            "entry": 210 + i,
            "input_ids": [int(x) for x in g.integers(2, V, 41)],
            "loss_start": 4,
            "kind": "sup",
            "mode": "think",
            "think_end": 34,
            "think_tokens": 30,
        }
        for i in range(2)
    ]
    cfg = S.SFTConfig(
        steps=2,
        rows_per_step=2,
        rows_per_pass=2,
        max_train_passes=3,
        t2_prob=0.20,  # favor T=3
        ret_frac=0.0,
        lr=2.0e-4,
        gate_lr_mult=25.0,
        gm_lr_mult=12.0,
        lora_lr=1.5e-5,
        lam_kl=0.1,
        kl_topk=16,
        lam_stop=0.0,
        anchor_dropout=1.0,
        partial_anchor_dropout=True,
        cot_elision_prob=1.0,
        cot_elision_frac=0.25,
        prog_margin_w=1.0,
        prog_margin_d1=0.05,
        prog_margin_prev=0.025,
        tie_stream_gates=True,
        warmstart_entry=str(ent_ckpt),
        warmstart_entry_min_gs=0.05,
    )
    tr = S.LoopSFT(m, rows, [], cfg, tmp_path / "run_v41")
    est0 = LP.entry_stats(m.loop)
    assert abs(est0["p1"]["gs_tanh_mean_abs"] - 0.05) < 1e-4
    assert abs(est0["p1"]["gm_mean_abs"] - 0.012) < 1e-5
    rec1 = tr.train_step()
    rec2 = tr.train_step()
    assert rec1["force_carry"] is True and rec2["force_carry"] is True
    assert rec1["grad_norm_gate_gs"] > 0.0 or rec2["grad_norm_gate_gs"] > 0.0
    assert rec1["prog"] >= 0.0 and rec2["prog"] >= 0.0


def test_warmstart_entry_from_sushi_export_and_pass_clamp(tmp_path):
    """P1-1 regression: load_warmstart_entry supports sushi `entry.p{q}.*` keys, clamps passes=2 -> passes=3, and ties stream gates."""
    donor2 = _stem_model(core=(22, 23), passes=2, coda_lora_layers=1)
    rng = np.random.default_rng(17)
    dflat = LP.loop_to_tensors(donor2.loop)
    # Fill full width with distinct per-channel values so tie_stream_gates averaging is observable
    gs_raw = rng.uniform(-0.02, 0.08, size=donor2.loop["entry"][1]["gs"].shape).astype(np.float32)
    gm_raw = rng.uniform(-0.03, 0.03, size=donor2.loop["entry"][1]["gm"].shape).astype(np.float32)
    dflat["loop.entry.p1.gs"] = gs_raw
    dflat["loop.entry.p1.gm"] = gm_raw
    donor2.set_loop(LP.tensors_to_loop(dflat, donor2.spec))
    d_ckpt = tmp_path / "d2_ckpt"
    LP.save_loop(d_ckpt / "loop", donor2.spec, donor2.loop)
    d_sushi = tmp_path / "d2_sushi"
    EXP.export(d_ckpt, d_sushi)

    # Target model has passes=3 (entries p1 and p2), loaded from 2-pass sushi export `entry.safetensors` (`entry.p1.*` only!)
    target3 = _stem_model(core=(22, 23), passes=3, coda_lora_layers=1)
    rows = _rows(2)
    cfg = S.SFTConfig(
        steps=1, rows_per_step=2, rows_per_pass=2, max_train_passes=3,
        tie_stream_gates=True, warmstart_entry=str(d_sushi), warmstart_entry_min_gs=0.04,
    )
    _ = S.LoopSFT(target3, rows, [], cfg, tmp_path / "run_ws_sushi")
    tflat = LP.loop_to_tensors(target3.loop)
    # Both p1 and clamped p2 must be populated and stream-tied (zero variance along last axis, >= 0 for gs)
    for pq in ("p1", "p2"):
        gs_q = tflat[f"loop.entry.{pq}.gs"]
        gm_q = tflat[f"loop.entry.{pq}.gm"]
        assert np.all(gs_q >= 0.0)
        assert float(np.max(np.abs(gs_q - gs_q[:, :1]))) == 0.0
        assert float(np.max(np.abs(gm_q - gm_q[:, :1]))) == 0.0


def test_untouched_deeper_pass_entries_frozen_and_clip_telemetry(tmp_path):
    """On a T=2 step of a 4-pass model, entry.p2 and entry.p3 must suffer ZERO weight decay and ZERO Adam m/v drift,
    while per-pass entry_steps survive checkpoint save/load and clip_scale/clip_scale_loop reflect string groups."""
    m = _stem_model(core=(22, 23), passes=4, coda_lora_layers=1, b_init_scale=8.0)
    rows = _rows(3)
    cfg = S.SFTConfig(
        steps=6,
        rows_per_step=2,
        rows_per_pass=2,
        max_train_passes=4,
        t2_prob=0.90,
        lr=2e-4,
        gate_lr_mult=15.0,
        lora_lr=3e-5,
        wd=0.1,  # intentionally huge wd to prove untouched p2/p3 suffer ZERO weight-decay shrinkage!
        lam_kl=0.1,
        kl_topk=16,
        indep_cursors=True,
    )
    tr = S.LoopSFT(m, rows, [], cfg, tmp_path / "run_sparse_depth", log=lambda _r: None)
    init_t = LP.loop_to_tensors(m.loop)

    # Force step 0 to run at depth T=2 only
    orig_plan = tr.plan
    tr.plan = lambda _s: [(rows[:2], 2)]
    r1 = tr.train_step()
    assert r1["depths"] == [2]
    assert tr.entry_steps == {1: 1, 2: 0, 3: 0}
    after_t2 = LP.loop_to_tensors(m.loop)
    assert not np.array_equal(after_t2["loop.entry.p1.a"], init_t["loop.entry.p1.a"])
    for q in (2, 3):
        for name in LP.ENTRY_NAMES:
            k = f"loop.entry.p{q}.{name}"
            assert np.array_equal(after_t2[k], init_t[k]), f"untouched {k} mutated on T=2 step!"
            assert np.all(tr.opt["m"][k] == 0.0) and np.all(tr.opt["v"][k] == 0.0)

    # Save and reload checkpoint: entry_steps must round-trip cleanly
    ck = tr.save()
    m2 = _stem_model(core=(22, 23), passes=4, coda_lora_layers=1, b_init_scale=8.0)
    tr2 = S.LoopSFT(m2, rows, [], cfg, tmp_path / "run_sparse_depth_resumed", log=lambda _r: None)
    tr2.load(ck)
    assert tr2.entry_steps == {1: 1, 2: 0, 3: 0}

    # Now force a T=3 step: p1 & p2 update, p3 remains bit-identical!
    tr2.plan = lambda _s: [(rows[:2], 3)]
    tr2.train_step()
    assert tr2.entry_steps == {1: 2, 2: 1, 3: 0}
    after_t3 = LP.loop_to_tensors(m2.loop)
    assert not np.array_equal(after_t3["loop.entry.p2.a"], init_t["loop.entry.p2.a"])
    for name in LP.ENTRY_NAMES:
        k = f"loop.entry.p3.{name}"
        assert np.array_equal(after_t3[k], init_t[k]), f"untouched {k} mutated on T=3 step!"
    tr.plan = orig_plan

    # String-keyed v4 groups: clip_scale tracks 'lora' and clip_scale_loop tracks min entry clip scale
    params = {
        "loop.entry.p1.gs": np.zeros((4, 8), np.float32),
        "loop.entry.p1.a": np.zeros((16, 4), np.float32),
        "loop.core.blocks.22.attn.linears.wq_a.lora_b": np.zeros((4, 8), np.float32),
    }
    grads = {
        "loop.entry.p1.gs": np.full((4, 8), 0.01, np.float32),
        "loop.entry.p1.a": np.full((16, 4), 10.0, np.float32),  # norm = 80 -> clip scale ~ 1/80
        "loop.core.blocks.22.attn.linears.wq_a.lora_b": np.full((4, 8), 2.0, np.float32),  # norm ~ 11.3 -> < 1
    }
    lr_of, wd_of = S.lr_groups(cfg, 1.0, 1.0)
    _, _, st = LP.clip_and_adam_groups(
        params, grads, 1, T.new_opt(params), lr_of=lr_of, group_of=S.param_group_of, wd_of=wd_of, clip=1.0
    )
    assert st["clip_scale"] < 0.2
    assert st["clip_scale_loop"] is not None and st["clip_scale_loop"] < 0.05


def test_lumped_kl_exact_when_student_tail_exceeds_teacher_tail():
    """Verify (k+1)-bin lumped KL in head_ce_kl matches exact Gibbs KL when q_tail > p_tail."""
    m = _stem_model(core=(22, 23), passes=2, coda_lora_layers=1, b_init_scale=8.0, fp32=True)
    row = _rows(1)[0]
    h, pre, _, _ = m.forward(row, {L: {} for L in m.layers}, 2.0, keep=False)
    ids, ls = row["input_ids"], int(row["loss_start"])
    n = len(ids) - ls
    k = 8
    rel = np.arange(n, dtype=np.int64)
    # Sharper teacher (low tail) vs flattened student (higher q_tail > p_tail)
    idx, rlp, _ = LP.teacher_topk(m, h * 2.5, pre, rel + ls - 1, k=k)
    kl = {"rel": rel, "idx": idx, "lp": rlp, "w": 1.0}
    _, _, info = LP.head_ce_kl(m, h * 0.4, pre, ids, ls, ce_w=np.zeros(n, np.float32), kl=kl)

    # Exact (k+1)-bin lumped KL reference
    hidden = LP.final_collapse(h * 0.4, pre, m.norm, m.cfg["rms_norm_eps"])
    lg = LP._logits(hidden[ls - 1 : len(ids) - 1], m.head)
    lse = mx.logsumexp(lg, axis=-1, keepdims=True)
    s_top = mx.take_along_axis(lg, idx, axis=-1) - lse
    p_top = mx.exp(rlp)
    p_tail = mx.maximum(1.0 - mx.sum(p_top, axis=-1), 1e-7)
    q_tail = mx.maximum(1.0 - mx.minimum(mx.sum(mx.exp(s_top), axis=-1), 1.0 - 1e-7), 1e-7)
    assert bool(mx.any(q_tail > p_tail).item())
    exact = float(mx.mean(mx.maximum(mx.sum(p_top * (rlp - s_top), axis=-1) + p_tail * (mx.log(p_tail) - mx.log(q_tail)), 0.0)).item())
    assert info["kl_mean"] == pytest.approx(exact, rel=1e-5, abs=1e-6)


def test_shared_chain_val_multi_bit_exact():
    """Shared-chain val_nll_multi + cached Stock T=1 in val_record must match separate-depth val_nll bit-for-bit."""
    import loop_sft_train as TR

    m = _stem_model(core=(22, 23), passes=4, coda_lora_layers=1, b_init_scale=8.0)
    rng = np.random.default_rng(77)
    flat = LP.loop_to_tensors(m.loop)
    for k in list(flat):
        if k.endswith((".lora_b", ".gs", ".gm")):
            flat[k] = (0.08 * rng.standard_normal(flat[k].shape)).astype(np.float32)
    m.set_loop(LP.tensors_to_loop(flat, m.spec))

    rows = _rows(3)
    # Mix in a masked row as well to exercise loss_mask selection parity
    rows[2] = dict(rows[2], loss_mask=[0] * 4 + [1, 0, 1] * ((len(rows[2]["input_ids"]) - 4) // 3) + [1] * ((len(rows[2]["input_ids"]) - 4) % 3))

    # Legacy 6 separate passes
    ref_t = S.val_nll(m, rows, [1, 2, 3, 4], scale=2.0)
    ref_ctl = S.val_nll(m, rows, [1], scale=2.0, control_t1=True)[1]
    ref_anc = S.val_nll(m, rows, [2], scale=2.0, ablate=LP.anchor_only_loop)[2]

    # Single shared-chain multi-depth pass
    fast = S.val_nll_multi(m, rows, [1, 2, 3, 4], scale=2.0, include_control_t1=True, include_anchor_t2=True)
    for d in (1, 2, 3, 4):
        assert fast[d] == ref_t[d], f"depth {d}: {fast[d]} != {ref_t[d]}"
    assert fast["control_t1"] == ref_ctl
    assert fast["anchor_t2"] == ref_anc

    # Verify val_record stock_t1_cache populates on step 0 and reuses exact T=1 on step 100
    cache = {}
    r0 = TR.val_record(m, rows, [1, 2, 3, 4], 2.0, 0, False, 0, "val", stock_t1_cache=cache)
    assert len(cache) == 1 and next(iter(cache.values())) == ref_t[1]
    assert r0["nll_by_T"][1] == ref_t[1]
    r100 = TR.val_record(m, rows, [1, 2, 3, 4], 2.0, 0, False, 100, "val", stock_t1_cache=cache)
    for d in (1, 2, 3, 4):
        assert r100["nll_by_T"][d] == ref_t[d]
    assert r100["nll_t1_control"] == ref_ctl
    assert r100["nll_by_T_anchor"][2] == ref_anc
    assert r100["state_gain_t2"] == ref_anc - ref_t[2]
    assert r100["loop_gain_by_T"][2] == ref_ctl - ref_t[2]
