"""CPU tests of the looped-Qwen layout ("stem" mode) and the SFT head on the REAL block.Layer with synthetic weights:

1. T = 1 is the stock model (no adapter anywhere) bit for bit; T = 2 / 3 at init (gates 0, LoRA B = 0) likewise.
2. The teacher (s_0 through the frozen coda) is the stock model's final state bit for bit, whatever the loop adapters.
3. Only loop parameters get gradients (core LoRA, coda LoRA, entries); the prelude and pass 0 are detached.
4. The stem backward agrees with Richardson finite differences for every loop group at T = 2 and 3.
5. head_ce_kl: chunked loss and (d h, d pre) equal an unchunked autodiff reference; KL(teacher = self) = 0.
6. AdamW decoupled weight decay; stem save/load round trip.
"""
import math

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import block
from exl3_mlx import loop as LP
from exl3_mlx import stqtrain as T
from exl3_mlx.hc import final_collapse
from test_block_synthetic import D
from test_loop import V, _chain_grads, _fd_check, _model, _rows


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _stem(passes=2, **kw):
    m = _model(core=(22, 24), passes=passes, mode="stem", **kw)
    return m, {L: {} for L in m.layers}


def _same(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))


def _open(loop, g, b_std=0.2, gate=0.3):
    for e in loop["entry"].values():
        e["gs"] = mx.array((gate * g.standard_normal(e["gs"].shape)).astype(np.float32))
        e["gm"] = mx.array((gate * g.standard_normal(e["gm"].shape)).astype(np.float32))
        e["b"] = mx.array((0.05 * g.standard_normal(e["b"].shape)).astype(np.float32))
    for part in ("core_lora", "coda_lora"):
        for L, d in loop[part].items():
            loop[part][L] = {s: (a, mx.array((b_std * g.standard_normal(b.shape)).astype(np.float32)))
                             for s, (a, b) in d.items()}
    return loop


def test_stem_T1_and_init_are_stock_bitwise():
    m, none = _stem(passes=3)
    rows = _rows()
    stock = T.Model.logprobs_batched(m, rows, none, 2.0)
    m.set_loop(m.new_loop())
    for t in (1, 2, 3):
        m.passes = t
        assert _same(m.logprobs_batched(rows, none, 2.0), stock), t


def test_stem_teacher_is_the_stock_state_and_only_loop_keys_train():
    m, none = _stem(passes=2)
    rows = _rows()
    m.set_loop(_open(m.new_loop(), np.random.default_rng(1)))
    m.passes = 1
    sh, sp = m.final_states(rows, none, 2.0)
    m.passes = 2
    seen = {}

    def head_fn(i, h, pre, teacher):
        seen[i] = teacher
        return mx.ones(h.shape, dtype=h.dtype), mx.ones(pre.shape, dtype=pre.dtype), {}

    out = m.rows_grads_fn(rows, none, 2.0, head_fn, teacher=True)
    for i in range(len(rows)):
        assert mx.array_equal(seen[i][0], sh[i]).item() and mx.array_equal(seen[i][1], sp[i]).item()
    for per, info in out:
        assert per == {}  # no B20 / prelude / pass-0 grads
        keys = set(info["loop_grads"])
        assert keys == set(LP.loop_to_tensors(m.loop))
        assert any(k.startswith("loop.core.") for k in keys) and any(k.startswith("loop.coda.") for k in keys)
        assert np.abs(info["loop_grads"]["loop.entry.p1.gs"]).max() > 0


@pytest.mark.parametrize("passes", [2, 3])
def test_stem_bptt_matches_finite_differences(monkeypatch, passes):
    monkeypatch.setattr(block, "quantize_activation", lambda x, kind="fp8": x)
    m, none = _stem(passes=passes, fp32=True, fixed_routes=True)
    rows = _rows(n=1, s=(24,))
    g = np.random.default_rng(5)
    loop = _open(m.new_loop(), g)
    m.set_loop(loop)
    s = len(rows[0]["input_ids"]) - 1
    c_h = [mx.array(g.standard_normal((s, 4, D)).astype(np.float32))]
    c_p = [mx.array(g.standard_normal((s, 4)).astype(np.float32))]
    grads = _chain_grads(m, rows, none, 2.0, c_h, c_p)
    assert not any(k.startswith("blocks.") for k in grads)  # nothing outside the loop gets a gradient
    keys = ["loop.core.blocks.22.attn.linears.wq_a.lora_b", "loop.core.blocks.23.ffn.shared_experts.w2.lora_a",
            "loop.coda.blocks.24.attn.linears.wo_b.lora_b", "loop.entry.p1.gs", "loop.entry.p1.gm",
            "loop.entry.p1.a", "loop.entry.p1.b"]
    if passes == 3:
        keys += ["loop.entry.p2.gs", "loop.entry.p2.gm"]
    allp = LP.loop_to_tensors(loop)
    worst = sorted((_fd_check(m, rows, none, loop, k, allp[k], grads[k], c_h, c_p, g) for k in keys), reverse=True)
    assert worst[0][0] <= 1e-3, worst[:3]


# ------------------------------------------------------------------------------------------------ head
def _ref_loss(m, h, pre, ids, ls, ce_w, kl, stop):
    hidden = final_collapse(h, pre, m.norm, m.cfg["rms_norm_eps"])
    s = len(ids) - 1
    lg = (hidden[ls - 1:s].astype(mx.bfloat16) @ m.head.T).astype(mx.float32)
    lse = mx.logsumexp(lg, axis=-1)
    t = mx.array(np.asarray(ids[ls:], np.int32))
    lp_t = mx.take_along_axis(lg, t[:, None], axis=-1)[:, 0] - lse
    loss = -mx.sum(lp_t * mx.array(ce_w))
    rel = mx.array(np.asarray(kl["rel"], np.int32))
    s_top = mx.take_along_axis(lg[rel], kl["idx"], axis=-1) - lse[rel][:, None]
    p = mx.exp(kl["lp"])
    kl_top = mx.sum(p * (kl["lp"] - s_top), axis=-1)
    pt = mx.maximum(1.0 - mx.sum(p, axis=-1), 1e-7)
    qt = mx.maximum(1.0 - mx.minimum(mx.sum(mx.exp(s_top), axis=-1), 1.0 - 1e-7), 1e-7)
    loss = loss + kl["w"] * mx.mean(kl_top + mx.maximum(pt * (mx.log(pt) - mx.log(qt)), 0.0))
    msk = mx.array(np.asarray(stop["mask"], np.float32))
    if "ids" in stop:  # unvectorised on purpose: one guarded token at a time
        tot = mx.array(0.0)
        for j, t_id in enumerate(stop["ids"]):
            gap = mx.maximum(lg[:, t_id] - lse - stop["ref"][:, j], 0.0)
            tot = tot + mx.sum(gap * gap * msk)
        return loss + stop["w"] * tot / max(1.0, float(np.sum(stop["mask"])))
    gap = mx.maximum(lg[:, stop["id"]] - lse - stop["ref"], 0.0)
    return loss + stop["w"] * mx.sum(gap * gap * msk) / max(1.0, float(np.sum(stop["mask"])))


def test_head_ce_kl_matches_unchunked_autodiff():
    m, none = _stem(passes=2)
    rows = _rows(n=1, s=(70,))
    m.set_loop(_open(m.new_loop(), np.random.default_rng(2)))
    hs, pres = m.final_states(rows, none, 2.0)
    h = hs[0].astype(mx.float32)
    pre = pres[0]
    ids, ls = rows[0]["input_ids"], 5
    n = len(ids) - 1 - ls + 1
    g = np.random.default_rng(3)
    ce_w = (np.ones(n) / n).astype(np.float32)
    ce_w[7] = 0.0  # a masked target (the short-trace </think> rule)
    rel = np.arange(n - 40, n)
    tl = m.final_states(rows, none, 2.0)  # any distribution works as a teacher
    idx, lp, ex = LP.teacher_topk(m, tl[0][0], tl[1][0], rel + ls - 1, k=16, extra_ids=(3,))
    kl = {"rel": rel, "idx": idx, "lp": lp + mx.array((0.3 * g.standard_normal(lp.shape)).astype(np.float32)), "w": 0.4}
    stop_ref = mx.array((g.standard_normal(n) - 8).astype(np.float32))
    stop = {"id": 3, "mask": (np.arange(n) < 30), "ref": stop_ref, "w": 0.7}
    dh, dpre, info = LP.head_ce_kl(m, h, pre, ids, ls, ce_w=ce_w, kl=kl, stop=stop, chunk=16)
    _, (rh, rp) = mx.vjp(lambda a, b: _ref_loss(m, a, b, ids, ls, ce_w, kl, stop), [h, pre], [mx.array(1.0)])
    assert np.allclose(np.array(dh), np.array(rh), rtol=1e-4, atol=1e-6)
    assert np.allclose(np.array(dpre), np.array(rp), rtol=1e-4, atol=1e-6)
    want = float(_ref_loss(m, h, pre, ids, ls, ce_w, kl, stop).item())
    got = info["ce_sum"] + 0.4 * info["kl_mean"] + 0.7 * info["stop_mean"]
    assert got == pytest.approx(want, rel=1e-5)


def test_head_ce_kl_guards_several_stop_tokens():
    """B': the one-sided guard on </think> AND EOS inside the thinking (B-200 stopped mid-thought with EOS); gradients
    and loss match the unchunked reference, and with one id it is the old single-token guard."""
    m, none = _stem(passes=2)
    rows = _rows(n=1, s=(70,))
    m.set_loop(_open(m.new_loop(), np.random.default_rng(2)))
    hs, pres = m.final_states(rows, none, 2.0)
    h, pre = hs[0].astype(mx.float32), pres[0]
    ids, ls = rows[0]["input_ids"], 5
    n = len(ids) - 1 - ls + 1
    g = np.random.default_rng(4)
    ce_w = (np.ones(n) / n).astype(np.float32)
    rel = np.arange(n - 20, n)
    tl = m.final_states(rows, none, 2.0)
    idx, lp, _ = LP.teacher_topk(m, tl[0][0], tl[1][0], rel + ls - 1, k=16)
    kl = {"rel": rel, "idx": idx, "lp": lp, "w": 0.3}
    ref2 = mx.array((g.standard_normal((n, 2)) - 6).astype(np.float32))  # low enough that both gaps are active
    stop2 = {"ids": [3, 1], "mask": (np.arange(n) < 40), "ref": ref2, "w": 0.9}
    dh, dpre, info = LP.head_ce_kl(m, h, pre, ids, ls, ce_w=ce_w, kl=kl, stop=stop2, chunk=16)
    _, (rh, rp) = mx.vjp(lambda a, b: _ref_loss(m, a, b, ids, ls, ce_w, kl, stop2), [h, pre], [mx.array(1.0)])
    assert np.allclose(np.array(dh), np.array(rh), rtol=1e-4, atol=1e-6)
    assert np.allclose(np.array(dpre), np.array(rp), rtol=1e-4, atol=1e-6)
    assert info["stop_mean"] > 0
    one = {"ids": [3], "mask": stop2["mask"], "ref": ref2[:, :1], "w": 0.9}
    old = {"id": 3, "mask": stop2["mask"], "ref": ref2[:, 0], "w": 0.9}
    a = LP.head_ce_kl(m, h, pre, ids, ls, ce_w=ce_w, kl=kl, stop=one, chunk=16)[2]["stop_mean"]
    b = LP.head_ce_kl(m, h, pre, ids, ls, ce_w=ce_w, kl=kl, stop=old, chunk=16)[2]["stop_mean"]
    assert a == pytest.approx(b, rel=1e-6) and info["stop_mean"] > a

def test_kl_against_itself_is_zero():
    m, none = _stem(passes=2)
    rows = _rows(n=1, s=(40,))
    m.set_loop(m.new_loop())
    hs, pres = m.final_states(rows, none, 2.0)
    ids, ls = rows[0]["input_ids"], 5
    n = len(ids) - 1 - ls + 1
    rel = np.arange(n)
    idx, lp, _ = LP.teacher_topk(m, hs[0], pres[0], rel + ls - 1, k=V)  # the whole vocabulary: no tail
    _, _, info = LP.head_ce_kl(m, hs[0], pres[0], ids, ls, ce_w=np.zeros(n, np.float32),
                               kl={"rel": rel, "idx": idx, "lp": lp, "w": 1.0})
    assert abs(info["kl_mean"]) < 1e-5


# ------------------------------------------------------------------------------------------------ optimizer / io
def test_adamw_decoupled_decay():
    g = np.random.default_rng(0)
    params = {"loop.core.x": g.standard_normal((4, 3)).astype(np.float32),
              "loop.entry.p1.gs": g.standard_normal(5).astype(np.float32)}
    grads = {k: g.standard_normal(v.shape).astype(np.float32) for k, v in params.items()}
    a, _, _ = LP.clip_and_adam_groups(dict(params), grads, 1, T.new_opt(params), lr_of=lambda k: 1e-3, clip=1e9)
    b, _, _ = LP.clip_and_adam_groups(dict(params), grads, 1, T.new_opt(params), lr_of=lambda k: 1e-3, clip=1e9,
                                      wd_of=lambda k: 0.0 if LP.is_gate_key(k) else 0.01)
    assert np.allclose(b["loop.core.x"], a["loop.core.x"] - 1e-3 * 0.01 * params["loop.core.x"], atol=1e-8)
    assert np.array_equal(b["loop.entry.p1.gs"], a["loop.entry.p1.gs"])


def test_cosine_lr_shape():
    lrs = [LP.cosine_lr(s, 100) for s in range(100)]
    assert lrs[0] == pytest.approx(0.2) and lrs[4] == pytest.approx(1.0)
    assert lrs[-1] == pytest.approx(0.1, abs=1e-3) and all(x <= 1.0 for x in lrs)


def test_stem_save_load_round_trip(tmp_path):
    m, _ = _stem(passes=3)
    loop = _open(m.new_loop(), np.random.default_rng(9))
    LP.save_loop(tmp_path / "loop", m.spec, loop)
    spec, back = LP.load_loop(tmp_path / "loop")
    assert spec == m.spec
    a, b = LP.loop_to_tensors(loop), LP.loop_to_tensors(back)
    assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)
    assert sorted(back["coda_lora"]) == [24] and sorted(back["core_lora"]) == [22, 23]
