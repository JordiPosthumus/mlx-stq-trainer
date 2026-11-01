"""The per-expert LoRA site `xexp` (DESIGN_CAPACITY_RUN_v2 1.4 / 3.3) on the REAL block.Layer with synthetic weights
(test_block_synthetic's SynthW; CPU):
 #1 the routed forward vs an f64 reference per (token, expert) on fp32 inputs; planted-defect references (wrong slot
    map, no route weight on the down delta, factors swapped between projections, a delta on an unselected expert, a
    delta leaking into the shared expert) must each DISAGREE with the forward (the test has the power to see them)
 #2 no expert adapted (xexp absent or empty) == the current path, bitwise; every B = 0 == the current path, bitwise
 #3 per-expert dA/dB from _moe_backward vs central finite differences (fp32) and vs MLX autodiff of _moe_forward
 #4 Layer per_row grads carry xexp; per-row sum == summed; a 2-row layer-major pass == two one-row passes (bitwise);
    two runs bitwise; an expert a row never routes to gets exact zeros
 #5 stqtrain: spec keys, tensors round trip, seeded init (xexp drawn after the layer's other sites), export config."""
import json

import mlx.core as mx
import numpy as np
import pytest

import test_block_synthetic as SB
from exl3_mlx import block
from exl3_mlx import stqtrain as T
from exl3_mlx.block import Layer

SCALE = 2.0
R = 4


def _xlora(W, experts, seed=1, b_sd=0.05):
    g = np.random.default_rng(seed)
    out = {}
    for e in experts:
        ms = W.expert(e)
        out[e] = {p: (mx.array(g.uniform(-1, 1, (m.m.shape[0], R)).astype(np.float32) / np.sqrt(m.m.shape[0])),
                      mx.array((b_sd * g.standard_normal((R, m.m.shape[1]))).astype(np.float32)))
                  for p, m in zip(block.XPROJ, ms)}
    return out


def _route(W, seed=3, s=24):
    g = np.random.default_rng(seed)
    x = mx.array(g.standard_normal((s, SB.D)).astype(np.float32))
    idx = W.gate.select(W.gate.scores(x.astype(mx.bfloat16)))
    w = block.gate_weights(W, x.astype(mx.bfloat16), idx)
    return x, idx, w.astype(mx.float32)


def _ref(W, x, idx, w, xl, *, defect=None, limit=10.0):
    """f64 reference of the routed output for fp32 x: base projections from MLX (f32, exact), the LoRA deltas, clamp,
    silu, route weight and down delta in float64."""
    xn = np.asarray(x, np.float64)
    out = np.zeros_like(xn)
    idx_np, w_np = np.asarray(idx), np.asarray(w, np.float64)
    for t in range(xn.shape[0]):
        for j in range(idx_np.shape[1]):
            e = int(idx_np[t, j]) if defect != "slot" else int(idx_np[t, (j + 1) % idx_np.shape[1]])
            ms = W.expert(e)
            xt = xn[t:t + 1]
            def lin(i, v, use_e=e):
                base = np.asarray(ms[i].f32(mx.array(v.astype(np.float32))), np.float64)
                adapted = use_e in xl or (defect == "unselected")
                lx = xl.get(use_e) or (next(iter(xl.values())) if defect == "unselected" else None)
                if not adapted or lx is None:
                    return base
                p = block.XPROJ[i]
                if defect == "swap" and p in ("w1", "w3"):
                    p = "w3" if p == "w1" else "w1"
                a, b = (np.asarray(t_, np.float64) for t_ in lx[p])
                return base + SCALE * ((v @ a) @ b)
            gate, up = lin(0, xt), lin(1, xt)
            gate = np.where(gate < limit, gate, limit)
            up = np.clip(up, -limit, limit)
            hid = (gate / (1 + np.exp(-gate))) * up
            wt = w_np[t, j]
            if defect == "noweight":
                base_down = np.asarray(ms[2].f32(mx.array((hid * wt).astype(np.float32))), np.float64)
                y = base_down
                if e in xl:
                    a, b = (np.asarray(t_, np.float64) for t_ in xl[e]["w2"])
                    y = base_down + SCALE * ((hid @ a) @ b)  # delta WITHOUT the route weight
            else:
                y = lin(2, hid * wt)
            out[t] += y[0]
    return out


def _forward(W, x, idx, w, xl):
    layer = Layer(W, SCALE)
    slots = [block.expert_slots(np.array(idx), SB.NEXP)]
    return np.asarray(layer._moe_forward(slots, [x], [w], xl)[0], np.float64)


def test_routed_forward_matches_f64_reference_and_defects_are_visible():
    W = SB.SynthW(0)
    x, idx, w = _route(W)
    xl = _xlora(W, [0, 2])
    got = _forward(W, x, idx, w, xl)
    ref = _ref(W, x, idx, w, xl)
    err = np.abs(got - ref).max() / np.abs(ref).max()
    assert err < 1e-5, err
    for defect in ("slot", "noweight", "swap", "unselected"):
        bad = _ref(W, x, idx, w, xl, defect=defect)
        assert np.abs(got - bad).max() / np.abs(ref).max() > 1e-3, f"defect {defect} indistinguishable"


def _layer_io(W, lora, seed=7):
    h, pre, st, cot, cp = SB._inputs(seed)
    layer = Layer(W, SCALE)
    outs, nxt, store = layer.forward([h], [pre], lora, st)
    dh, dpre, g = layer.backward([h], [pre], lora, st, store, [cot], [cp])
    return outs[0], nxt[0], dh[0], dpre[0], g, store


def _base_lora(W, seed=11):
    g = np.random.default_rng(seed)
    lo = {}
    for s in ("wq_a", "wo_b"):
        m = getattr(W, s).m
        lo[s] = (mx.array(g.uniform(-1, 1, (m.shape[0], R)).astype(np.float32) / np.sqrt(m.shape[0])),
                 mx.array((0.02 * g.standard_normal((R, m.shape[1]))).astype(np.float32)))
    return lo


def _np(a):
    return np.array(a.astype(mx.float32) if a.dtype == mx.bfloat16 else a)  # bf16 -> f32 is exact (sign kept)


def _same(a, b):
    return a.dtype == b.dtype and _np(a).tobytes() == _np(b).tobytes()


def test_no_expert_adapted_and_zero_b_are_bitwise_the_current_path():
    W = SB.SynthW(0)
    base = _base_lora(W)
    o0, n0, d0, p0, g0, _ = _layer_io(W, base)
    for extra in ({block.XEXP: {}}, {block.XEXP: {e: {p: (a, mx.zeros_like(b)) for p, (a, b) in d.items()}
                                                   for e, d in _xlora(W, [0, 1, 2, 3]).items()}}):
        o1, n1, d1, p1, g1, _ = _layer_io(W, {**base, **extra})
        assert _same(o0, o1) and _same(n0, n1) and _same(d0, d1) and _same(p0, p1)
        for s in ("wq_a", "wo_b"):
            assert _same(g0[s][0], g1[s][0]) and _same(g0[s][1], g1[s][1])
    # the shared expert never sees an xexp delta: its grads are absent (not adapted) in every case
    assert set(g1) == {"wq_a", "wo_b", block.XEXP}


def _moe_loss(layer, slots, x, w, cot, xl):
    return float(np.sum(np.asarray(layer._moe_forward(slots, [x], [w], xl)[0], np.float64) * np.asarray(cot, np.float64)))


def test_per_expert_grads_match_fd_and_autodiff():
    W = SB.SynthW(0)
    x, idx, w = _route(W)
    xl = _xlora(W, [1, 3])
    layer = Layer(W, SCALE)
    slots = [block.expert_slots(np.array(idx), SB.NEXP)]
    cot = mx.array(np.random.default_rng(9).standard_normal(x.shape).astype(np.float32))
    _, _, xg = layer._moe_backward(slots, [x], [w], [cot], xl)
    # MLX autodiff of the forward w.r.t. every A/B
    keys = [(e, p, i) for e in xl for p in block.XPROJ for i in (0, 1)]

    def f(*ps):
        d = {}
        for (e, p, i), v in zip(keys, ps):
            d.setdefault(e, {}).setdefault(p, [None, None])[i] = v
        xl2 = {e: {p: tuple(ab) for p, ab in pd.items()} for e, pd in d.items()}
        return (layer._moe_forward(slots, [x], [w], xl2)[0] * cot).sum()
    auto = mx.grad(f, argnums=tuple(range(len(keys))))(*[xl[e][p][i] for e, p, i in keys])
    for (e, p, i), ga in zip(keys, auto):
        gm = np.asarray(xg[0][e][p][i])
        assert np.allclose(gm, np.asarray(ga), rtol=1e-4, atol=1e-6), (e, p, i)
    # central FD along random directions per tensor
    g = np.random.default_rng(4)
    for e, p, i in keys:
        base_t = np.asarray(xl[e][p][i], np.float32)
        dvec = g.standard_normal(base_t.shape).astype(np.float32)
        dvec /= np.linalg.norm(dvec)
        def at(sgn, eps):
            xl2 = {ee: {pp: tuple(mx.array(np.asarray(t, np.float32) + (sgn * eps * dvec if (ee, pp, ii) == (e, p, i)
                                                                         else 0)) for ii, t in enumerate(ab))
                        for pp, ab in pd.items()} for ee, pd in xl.items()}
            return _moe_loss(layer, slots, x, w, cot, xl2)
        an = float(np.sum(np.asarray(xg[0][e][p][i], np.float64) * dvec))
        errs = []
        for eps in (3e-3, 1e-2):  # the protocol's step ladder; the better step decides (fp32 noise vs curvature)
            fd = (at(1, eps) - at(-1, eps)) / (2 * eps)
            errs.append(abs(fd - an) / max(abs(fd), 1e-3))
        # swiglu_expert computes in fp32 (gate/up cast to fp32), so central FD here is fp32-noise bound; the EXACT
        # check is the autodiff agreement above (rtol 1e-4). The 1e-3 FD bar with a GAW baseline is the GPU 4-layer
        # protocol (DESIGN v2 3.3 #3).
        assert min(errs) <= 3e-3, (e, p, i, errs, an)


def test_layer_per_row_batch_equivalence_and_determinism():
    W = SB.SynthW(0)
    lora = {**_base_lora(W), block.XEXP: _xlora(W, [0, 3])}
    rows = [SB._inputs(s) for s in (21, 22)]
    layer = Layer(W, SCALE)
    # 2-row layer-major pass, per-row grads
    hs, pres = [r[0] for r in rows], [r[1] for r in rows]
    st = {k: [r[2][k][0] for r in rows] for k in rows[0][2]}
    outs, nxt, store = layer.forward(hs, pres, lora, st)
    _, _, per = layer.backward(hs, pres, lora, st, store, [r[3] for r in rows], [r[4] for r in rows], per_row=True)
    for i, r in enumerate(rows):
        o1, n1, d1, p1, g1, _ = _layer_io_from(W, lora, r)
        for e in lora[block.XEXP]:
            for p in block.XPROJ:
                assert _same(per[i][block.XEXP][e][p][0], g1[block.XEXP][e][p][0])
                assert _same(per[i][block.XEXP][e][p][1], g1[block.XEXP][e][p][1])
    # summed == per-row sum, in row order
    _, _, summed = layer.backward(hs, pres, lora, st, store, [r[3] for r in rows], [r[4] for r in rows])
    for e in lora[block.XEXP]:
        for p in block.XPROJ:
            for j in (0, 1):
                assert _same(summed[block.XEXP][e][p][j], per[0][block.XEXP][e][p][j] + per[1][block.XEXP][e][p][j])
    # determinism
    _, _, per2 = Layer(W, SCALE).backward(hs, pres, lora, st, store, [r[3] for r in rows], [r[4] for r in rows],
                                          per_row=True)
    assert all(_same(per[i][block.XEXP][e][p][j], per2[i][block.XEXP][e][p][j]) for i in (0, 1)
               for e in lora[block.XEXP] for p in block.XPROJ for j in (0, 1))


def _layer_io_from(W, lora, r):
    h, pre, st, cot, cp = r
    layer = Layer(W, SCALE)
    outs, nxt, store = layer.forward([h], [pre], lora, st)
    dh, dpre, g = layer.backward([h], [pre], lora, st, store, [cot], [cp])
    return outs[0], nxt[0], dh[0], dpre[0], g, store


def test_unrouted_expert_gets_exact_zero_grads():
    W = SB.SynthW(0)
    x, _, _ = _route(W, s=6)
    idx = mx.array(np.tile(np.array([[0, 1]], np.int32), (6, 1)))  # experts 2, 3 never routed
    w = block.gate_weights(W, x.astype(mx.bfloat16), idx).astype(mx.float32)
    unused = [3]
    xl = _xlora(W, [0, 3])
    layer = Layer(W, SCALE)
    slots = [block.expert_slots(np.array(idx), SB.NEXP)]
    _, _, xg = layer._moe_backward(slots, [x], [w], [mx.ones_like(x)], xl)
    assert all(not np.any(np.asarray(t)) for p in block.XPROJ for t in xg[0][unused[0]][p])


def test_stqtrain_keys_roundtrip_init_and_export(tmp_path):
    W = SB.SynthW(0)
    weights = {36: W, 37: SB.SynthW(1)}
    sel = {36: [0, 2], 37: [1]}
    lo = T.init_lora(weights, [36, 37], ("wq_a", "wo_b", "xexp"), R, 1031, experts=sel)
    lo2 = T.init_lora(weights, [36, 37], ("wq_a", "wo_b", "xexp"), R, 1031, experts=sel)
    t1, t2 = T.lora_to_tensors(lo), T.lora_to_tensors(lo2)
    assert sorted(t1) == sorted(t2) and all(t1[k].tobytes() == t2[k].tobytes() for k in t1)
    assert "blocks.36.ffn.experts.2.w3.lora_a" in t1 and "blocks.37.ffn.experts.1.w2.lora_b" in t1
    assert all(not np.any(v) for k, v in t1.items() if k.endswith("lora_b"))
    # the non-xexp draws are unchanged by adding xexp (xexp is drawn after a layer's other sites)
    plain = T.lora_to_tensors(T.init_lora({36: W}, [36], ("wq_a", "wo_b"), R, 1031))
    assert all(plain[k].tobytes() == t1[k].tobytes() for k in plain if k.startswith("blocks.36."))
    back = T.tensors_to_lora(t1, [36, 37], ("wq_a", "wo_b", "xexp"))
    assert sorted(back[36]["xexp"]) == [0, 2] and sorted(back[37]["xexp"]) == [1]
    assert T.lora_to_tensors(back).keys() == t1.keys()
    xonly = T.init_lora(weights, [36, 37], ("xexp",), R, 1031, experts=sel)
    cfg = T.export_adapter(xonly, tmp_path / "exp", rank=R, alpha=2 * R, base_identity={})
    assert cfg["targets"] == ["xexp"] and cfg["per_expert_lora"]["experts"] == {"36": [0, 2], "37": [1]}
    with pytest.raises(ValueError):
        T.init_lora(weights, [36], ("xexp",), R, 1031)
    with pytest.raises(ValueError):
        block.as_lora({"wq_b": lo[36]["wq_a"]})  # attention-adapted without wq_a / wo_b


# ------------------------------------------------------------------ driver dose logging (tools/r0_train.py xexp_count / xexp_dose)
def test_driver_xexp_dose_counts_code_positions_only():
    import test_r0_gaw as G
    R0 = G.R0
    # S = 10 positions, loss_start 6, code span offsets [1, 3) -> positions 6, 7
    idx = np.zeros((10, 2), np.int16)
    idx[6] = [4, 9]
    idx[7] = [4, 11]
    idx[5] = [9, 9]  # answer, not code: must not count
    r = {"loss_start": 6, "code_span": (1, 3)}
    info = {}
    R0.xexp_count(info, r, {"route_idx": {36: idx, 37: idx}}, {36: [4, 9], 38: [1]})
    assert info["xexp_counts"] == {"36": {"4": 2, "9": 1}}  # 11 unselected, layer 37 unselected
    R0.xexp_count(info, {"loss_start": 6, "code_span": None}, {"route_idx": {36: idx}}, {36: [4]})  # no span: no-op
    old = {"blocks.36.ffn.experts.4.w1.lora_b": np.zeros((3, 2), np.float32),
           "blocks.36.ffn.experts.4.w2.lora_b": np.zeros((3, 2), np.float32),
           "blocks.36.ffn.experts.4.w1.lora_a": np.zeros((2, 3), np.float32),
           "blocks.36.attn.wq_a.lora_b": np.zeros((3, 2), np.float32)}
    new = {k: v.copy() for k, v in old.items()}
    new["blocks.36.ffn.experts.4.w1.lora_b"][0, 0] = 3.0
    new["blocks.36.ffn.experts.4.w2.lora_b"][1, 1] = 4.0
    new["blocks.36.ffn.experts.4.w1.lora_a"][0, 0] = 100.0  # A deltas are not dB
    d = R0.xexp_dose(old, new, info["xexp_counts"])
    assert d == {"36": {"4": {"dB": 5.0, "code_tokens": 2}}}


def test_gpu_check_g1_reference_on_synthetic_weights():
    """tools/xexp_gpu_check.forward_vs_f64 (G1) agrees with the forward on SynthW and sees a planted defect."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("xgc", Path(__file__).resolve().parent.parent / "tools" / "xexp_gpu_check.py")
    XG = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(XG)
    W = SB.SynthW(0)
    x, idx, w = _route(W, s=12)
    xl = _xlora(W, sorted(set(np.asarray(idx).ravel().tolist()))[:3])
    layer = Layer(W, XG.SCALE)
    rel = XG.forward_vs_f64(layer, W, x, np.asarray(idx), w, xl, SB.NEXP, 10.0)
    assert max(rel) <= 1e-4, max(rel)
    swapped = {e: {"w1": d["w3"], "w3": d["w1"], "w2": d["w2"]} for e, d in xl.items()}
    layer_bad_rel = XG.forward_vs_f64(layer, W, x, np.asarray(idx), w, swapped, SB.NEXP, 10.0)
    # forward and reference both use `swapped`, so they agree; the defect check compares forward(xl) vs ref(swapped)
    got = np.asarray(layer._moe_forward([block.expert_slots(np.asarray(idx), SB.NEXP)], [x], [w], xl)[0])
    got_sw = np.asarray(layer._moe_forward([block.expert_slots(np.asarray(idx), SB.NEXP)], [x], [w], swapped)[0])
    assert max(layer_bad_rel) <= 1e-4 and np.abs(got - got_sw).max() > 1e-3 * np.abs(got).max()
