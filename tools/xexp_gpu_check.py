"""GPU validation of the per-expert LoRA site `xexp` on the REAL pack (coordinator 2026-11-01, c1 prerequisites):
  zero_b      Model.logprob with every selected expert's B = 0 == no adapter, bitwise (and routes identical), on real rows
  autodiff    per-expert dA/dB from Layer._moe_backward vs MLX autodiff of Layer._moe_forward on a REAL layer (real
              router + real STQ experts, fp32 expert path), rtol 1e-4; a planted defect (w1/w3 grads swapped) must fail
  fd          central FD of the same fp32 MoE loss along random directions, ladder (3e-3, 1e-2), better step <= 3e-3
              (the MoE expert path has no activation quantization, so FD is informative here, unlike the 4-layer loss)
  determinism one real layer forward + backward with nonzero xexp, twice: outputs + all grads bitwise
Writes one JSON; exit 0 iff every check passes.
  python tools/xexp_gpu_check.py --pack PACK --entries ROOT --data ROWS.jsonl --select SEL.json --out OUT.json"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "tools"))
from exl3_mlx import block  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.block import Layer  # noqa: E402

R = 16
SCALE = 2.0


def _np(a):
    return np.array(a.astype(mx.float32) if a.dtype == mx.bfloat16 else a)


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and _np(a).tobytes() == _np(b).tobytes()


def xlora_for(W, experts, seed, b_sd):
    g = np.random.default_rng(seed)
    out = {}
    for e in experts:
        ms = W.expert(e)
        out[e] = {p: (mx.array(g.uniform(-1, 1, (m.m.shape[0], R)).astype(np.float32) / np.sqrt(m.m.shape[0])),
                      mx.array((b_sd * g.standard_normal((R, m.m.shape[1]))).astype(np.float32)))
                  for p, m in zip(block.XPROJ, ms)}
    return out


def forward_vs_f64(layer, W, xf, idx_r, w_r, xl, nexp, lim, scale=SCALE):
    """G1: per (token, expert slot) rel L2 of Layer._moe_forward (one slot at a time) vs a float64 reference (base
    projections from MLX f32 on fp32 inputs, LoRA deltas / clamp / silu / route weight / down delta in float64)."""
    rel, memo = [], {}
    xn = np.asarray(xf, np.float64)
    w_np = np.asarray(w_r, np.float64)
    for j in range(idx_r.shape[1]):
        sl = [block.expert_slots(idx_r[:, j:j + 1], nexp)]
        got = np.asarray(layer._moe_forward(sl, [xf], [w_r[:, j:j + 1]], xl)[0], np.float64)
        for t in range(xn.shape[0]):
            e = int(idx_r[t, j])
            if e not in memo:
                memo[e] = W.expert(e)
            ms = memo[e]

            def lin(i, v):
                base = np.asarray(ms[i].f32(mx.array(v.astype(np.float32))), np.float64)
                if e not in xl:
                    return base
                A_, B_ = (np.asarray(q, np.float64) for q in xl[e][block.XPROJ[i]])
                return base + scale * ((v @ A_) @ B_)
            gate, up = lin(0, xn[t:t + 1]), lin(1, xn[t:t + 1])
            gate = np.where(gate < lim, gate, lim)
            up = np.clip(up, -lim, lim)
            ref = lin(2, (gate / (1 + np.exp(-gate))) * up * w_np[t, j])[0]
            rel.append(float(np.linalg.norm(got[t] - ref) / max(np.linalg.norm(ref), 1e-30)))
    return rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--entries", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--select", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--pin-data", default=None, help="frozen round0.rows.jsonl (PLAN_C1 6 #2: zero-B == dcdd272 refs)")
    ap.add_argument("--pin-entries", default=None, help="entries root holding the --pin-data rows")
    ap.add_argument("--pin-ref-dir", default=None, help="the dcdd272 reference dir (r0-ref: <row_id>.npy + .json)")
    a = ap.parse_args()
    import r0_train as R0
    t0 = time.time()
    sel = {int(L): [int(e) for e in v] for L, v in json.loads(Path(a.select).read_text()).items()}
    model = T.Model(a.pack)
    idx = T.index_entries(a.entries)
    rows = [r for g in R0.load_groups(a.data, idx, 16384) for r in g if r["entry"] is not None][:a.rows]
    res = {"rows": [r["i"] for r in rows], "select_layers": {str(L): len(v) for L, v in sel.items()}}

    # zero_b: no adapter vs xexp with B = 0 on every selected expert (+ routes)
    zero = {L: {block.XEXP: {e: {p: (A, mx.zeros_like(B)) for p, (A, B) in d.items()}
                             for e, d in xlora_for(model.weights[L], sel.get(L, []), 1, 0.05).items()}}
            for L in model.layers}
    empty = {L: {} for L in model.layers}
    zb = []
    for r in rows:
        lp0, lp1 = model.logprob(r, empty, SCALE), model.logprob(r, zero, SCALE)
        r0, r1 = model.routing(r, empty, SCALE), model.routing(r, zero, SCALE)
        zb.append(bool(np.asarray(lp0).tobytes() == np.asarray(lp1).tobytes()
                       and all(np.array_equal(r0[L][0], r1[L][0]) and r0[L][1].tobytes() == r1[L][1].tobytes()
                               for L in model.layers)))
    res["zero_b"] = {"rows_bitwise": zb, "PASS": all(zb)}

    # PLAN_C1 6 #2: zero-B logpi == the pinned dcdd272 base forward (its saved r0-ref arrays) BITWISE on >= 6 real rows
    if a.pin_data:
        pidx = T.index_entries(a.pin_entries)
        prow = [r for g in R0.load_groups(a.pin_data, pidx, 16384) for r in g]
        want = {"pos": 2, "incorrect": 2, "compile_error": 2}
        picked = []
        for r in prow:
            cls = "pos" if r["role"] == "pos" else r.get("neg_class")
            if want.get(cls, 0) > 0 and r["entry"] is not None:
                want[cls] -= 1
                picked.append((cls, r))
        pin = []
        for cls, r in picked:
            ref = np.load(Path(a.pin_ref_dir) / f"{R0.row_id(r)}.npy")
            sc = json.loads((Path(a.pin_ref_dir) / f"{R0.row_id(r)}.json").read_text())
            lp = np.asarray(model.logprob(r, zero, SCALE))
            pin.append({"i": r["i"], "class": cls, "trainer_git": sc.get("trainer_git"),
                        "bitwise": bool(lp.dtype == ref.dtype and lp.shape == ref.shape and lp.tobytes() == ref.tobytes())})
        res["zero_b_vs_pin"] = {"rows": pin, "PASS": len(pin) >= 6 and all(x["bitwise"] for x in pin)
                                and all(x["trainer_git"] == "dcdd272" for x in pin)}

    # PLAN_C1 6 #4: rows_grads at rpp 2 == two row_grads, bitwise, with nonzero xexp
    nz = {L: {block.XEXP: xlora_for(model.weights[L], sel.get(L, []), 13, 0.02)} for L in model.layers}
    fn = lambda nll: np.full(np.asarray(nll).shape, 0.01, np.float32)  # noqa: E731
    if len(rows) >= 2:
        pair = model.rows_grads(rows[:2], nz, SCALE, [fn, fn])
        single = [model.row_grads(r, nz, SCALE, fn) for r in rows[:2]]
        beq = True
        for (gp, ip), (gs, is_) in zip(pair, single):
            A_, B_ = T.lora_to_tensors(gp), T.lora_to_tensors(gs)
            beq &= sorted(A_) == sorted(B_) and all(A_[k].tobytes() == B_[k].tobytes() for k in A_)
            beq &= np.asarray(ip["logp"]).tobytes() == np.asarray(is_["logp"]).tobytes()
        res["batch_equiv_rpp2"] = {"PASS": bool(beq)}

    # autodiff + fd on a real layer's MoE (fp32 expert path); routed inputs from the real gate
    L = model.layers[0]
    W = model.weights[L]
    g = np.random.default_rng(3)
    D = W.config["hidden_size"]
    x = mx.array((g.standard_normal((32, D)) * 0.5).astype(np.float32))
    idx_ = W.gate.select(W.gate.scores(x.astype(mx.bfloat16)))
    w = block.gate_weights(W, x.astype(mx.bfloat16), idx_).astype(mx.float32)
    routed = sorted(set(np.asarray(idx_).ravel().tolist()))
    chosen = [e for e in sel.get(L, []) if e in routed][:2] or routed[:2]
    xl = xlora_for(W, chosen, 5, 0.05)
    layer = Layer(W, SCALE)
    slots = [block.expert_slots(np.array(idx_), W.config["n_routed_experts"])]
    cot = mx.array(g.standard_normal(x.shape).astype(np.float32))
    _, _, xg = layer._moe_backward(slots, [x], [w], [cot], xl)
    keys = [(e, p, i) for e in xl for p in block.XPROJ for i in (0, 1)]

    def f(*ps):
        d = {}
        for (e, p, i), v in zip(keys, ps):
            d.setdefault(e, {}).setdefault(p, [None, None])[i] = v
        return (layer._moe_forward(slots, [x], [w], {e: {p: tuple(ab) for p, ab in pd.items()}
                                                      for e, pd in d.items()})[0] * cot).sum()
    auto = mx.grad(f, argnums=tuple(range(len(keys))))(*[xl[e][p][i] for e, p, i in keys])
    ad = []
    for (e, p, i), ga in zip(keys, auto):
        gm, gref = np.asarray(xg[0][e][p][i]), np.asarray(ga)
        ad.append(float(np.abs(gm - gref).max() / max(np.abs(gref).max(), 1e-12)))
    swap = {"w1": "w3", "w3": "w1", "w2": "w2"}  # planted defect: w1/w3 grads exchanged
    planted = []
    for (e, p, i), ga in zip(keys, auto):
        gm = np.asarray(xg[0][e][swap[p]][i])
        gref = np.asarray(ga)
        if gm.shape == gref.shape:
            planted.append(float(np.abs(gm - gref).max() / max(np.abs(gref).max(), 1e-12)))
    _, _, xg_now = layer._moe_backward(slots, [x], [mx.ones_like(w)], [cot], xl)  # planted: route weight dropped
    nw = [float(np.abs(np.asarray(xg_now[0][e][p][i]) - np.asarray(ga)).max() / max(np.abs(np.asarray(ga)).max(), 1e-12))
          for (e, p, i), ga in zip(keys, auto)]
    res["autodiff"] = {"layer": L, "experts": chosen, "max_rel": max(ad), "PASS": max(ad) <= 1e-4,
                       "planted_w1w3_swap_min_rel": min(planted) if planted else None,
                       "planted_no_route_weight_max_rel": max(nw),
                       "planted_caught": bool(planted) and min(planted) > 1e-2 and max(nw) > 1e-2}

    def loss(xl2):
        return float(np.sum(np.asarray(layer._moe_forward(slots, [x], [w], xl2)[0], np.float64)
                            * np.asarray(cot, np.float64)))
    fd, sg = [], []
    for e, p, i in keys:
        base_t = np.asarray(xl[e][p][i], np.float32)
        dv = g.standard_normal(base_t.shape).astype(np.float32)
        dv /= np.linalg.norm(dv)

        def at(sgn, eps):
            return loss({ee: {pp: tuple(mx.array(np.asarray(t, np.float32) + (sgn * eps * dv if (ee, pp, ii) == (e, p, i)
                                                                             else 0)) for ii, t in enumerate(ab))
                              for pp, ab in pd.items()} for ee, pd in xl.items()})
        an = float(np.sum(np.asarray(xg[0][e][p][i], np.float64) * dv))
        best = None
        for eps in (3e-3, 1e-2):
            fdv = (at(1, eps) - at(-1, eps)) / (2 * eps)
            rel = abs(fdv - an) / max(abs(an), 1e-3)
            if best is None or rel < best[0]:
                best = (rel, fdv)
        fd.append(best[0])
        sg.append(bool(np.sign(best[1]) == np.sign(an)))
    # PLAN_C1 v2 G5: median <= 1e-3, max <= 1e-2, every sign agrees
    res["fd"] = {"median_rel": float(np.median(fd)), "max_rel": float(max(fd)), "signs_agree": all(sg),
                 "PASS": float(np.median(fd)) <= 1e-3 and max(fd) <= 1e-2 and all(sg)}

    # G1: nonzero-B forward vs an f64 reference per (token, expert slot), on a REAL row's FFN input at layer L
    r = rows[0]
    h, pre, state = T.load_entry(r["entry"], len(r["input_ids"]) - 1)
    lay0 = Layer(W, SCALE)
    _, _, st0 = lay0.forward([h], [pre], {}, state)
    xf = st0["ffn_side"][0][2].astype(mx.float32)[:64]
    idx_r = np.asarray(st0["idx"][0])[:64]
    w_r = st0["w"][0].astype(mx.float32)[:64]
    exps = sorted(set(idx_r.ravel().tolist()))
    xg1 = xlora_for(W, [e for e in exps if e in sel.get(L, [])][:6] or exps[:6], 17, 0.05)
    nexp = W.config["n_routed_experts"]
    lim = float(W.config["swiglu_limit"])
    rel = forward_vs_f64(lay0, W, xf, idx_r, w_r, xg1, nexp, lim)
    res["g1_forward_f64"] = {"layer": L, "row": r["i"], "pairs": len(rel), "adapted_experts": sorted(xg1),
                             "max_rel_l2": max(rel), "median_rel_l2": float(np.median(rel)), "PASS": max(rel) <= 1e-3}

    # determinism: one real layer fwd + bwd twice with nonzero xexp
    lo = {block.XEXP: xlora_for(W, sel.get(L, chosen), 7, 0.02)}
    outs = []
    for _ in range(2):
        lay = Layer(W, SCALE)
        o, n, st = lay.forward([h], [pre], lo, state)
        cot_h = mx.array(np.random.default_rng(11).standard_normal(o[0].shape).astype(np.float32)).astype(o[0].dtype)
        cot_p = mx.zeros_like(n[0])
        dh, dp, gr = lay.backward([h], [pre], lo, state, st, [cot_h], [cot_p])
        mx.eval(o[0], dh[0], dp[0])
        outs.append((o[0], dh[0], dp[0], gr))
    (o1, h1, p1, g1), (o2, h2, p2, g2) = outs
    same = _same(o1, o2) and _same(h1, h2) and _same(p1, p2)
    for e in g1[block.XEXP]:
        for p in block.XPROJ:
            for i in (0, 1):
                same &= _same(g1[block.XEXP][e][p][i], g2[block.XEXP][e][p][i])
    res["determinism"] = {"layer": L, "row": r["i"], "PASS": bool(same)}
    keys_ = [k for k in ("zero_b", "zero_b_vs_pin", "batch_equiv_rpp2", "g1_forward_f64", "autodiff", "fd", "determinism")
             if k in res]
    res["PASS"] = all(res[k]["PASS"] for k in keys_) and res["autodiff"]["planted_caught"]
    res["seconds"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    sys.exit(0 if res["PASS"] else 1)


if __name__ == "__main__":
    main()
