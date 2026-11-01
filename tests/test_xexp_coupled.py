"""PLAN_C1 6 #3: finite differences of the WRITTEN 0b loss through the coupled ipo_code path (ipo_step_grads: coefficient
pass -> dL/dc -> token cotangent -> backward) with the xexp site as the only trainable parameters, on the REAL MoE code
(block.Layer._moe_forward / _moe_backward over test_block_synthetic's SynthW, fp32 expert path; CPU). The model maps
each supervised token t to logp_t = base_t + K <readout_t, moe(x_t)> with fixed per-row x_t (routed by the real gate),
so logp is NONLINEAR in the xexp factors (clamp/silu/swiglu) and the backward is the trainer's own _moe_backward.
FD loss in float64 from the fp32 forward; ladder (3e-3, 1e-2) per direction, the better step decides; bar 1e-3 on the
median and every direction's sign. Planted defects (global sign, wrong partner, dropped route weight in the backward)
must go red."""
import mlx.core as mx
import numpy as np
import pytest

import test_block_synthetic as SB
import test_r0b_driver as D
from exl3_mlx import block
from exl3_mlx import stqtrain as T
from exl3_mlx.block import Layer

R0, OB = D.R0, D.OB
L0, K, RANK = 36, 0.5, 4
EXPERTS = (0, 1, 2, 3)


class XexpModel:
    """Duck-types the trainer's Model for ipo_step_grads (logprob / rows_grads / row_grads)."""

    def __init__(self, defect=None):
        self.W = SB.SynthW(0)
        self.layers = (L0,)
        self.defect = defect
        self._io = {}

    def io(self, row):
        key = row["i"]
        if key not in self._io:
            g = np.random.default_rng(1000 + int(row["i"]))
            n = len(row["input_ids"]) - row["loss_start"]
            x = mx.array((0.8 * g.standard_normal((n, SB.D))).astype(np.float32))
            idx = self.W.gate.select(self.W.gate.scores(x.astype(mx.bfloat16)))
            w = block.gate_weights(self.W, x.astype(mx.bfloat16), idx).astype(mx.float32)
            ro = (g.standard_normal((n, SB.D)) / np.sqrt(SB.D)).astype(np.float32)
            base = (-1.5 + 0.3 * g.standard_normal(n)).astype(np.float64)
            self._io[key] = (x, idx, w, ro, base, [block.expert_slots(np.array(idx), SB.NEXP)])
        return self._io[key]

    def _logp(self, row, lora, scale):
        x, idx, w, ro, base, slots = self.io(row)
        xl = lora[L0].get(block.XEXP, {})
        y = np.asarray(Layer(self.W, scale)._moe_forward(slots, [x], [w], xl)[0], np.float64)
        y0 = np.asarray(Layer(self.W, 0.0)._moe_forward(slots, [x], [w], {})[0], np.float64)
        return (base + K * np.sum((y - y0) * ro, axis=1)).astype(np.float64)

    def logprob(self, row, lora, scale):
        return self._logp(row, lora, scale)

    def rows_grads(self, rows, lora, scale, fns):
        return [self.row_grads(r, lora, scale, f) for r, f in zip(rows, fns)]

    def row_grads(self, row, lora, scale, fn):
        x, idx, w, ro, base, slots = self.io(row)
        logp = self._logp(row, lora, scale)
        cot = np.asarray(fn(-logp), np.float32)  # dL/dNLL_t
        sgn = -1.0 if self.defect == "global_sign" else 1.0
        dy = mx.array((sgn * -cot[:, None] * K * ro).astype(np.float32))  # dL/dy_t = -cot_t K readout_t
        wb = [mx.ones_like(w)] if self.defect == "no_route_weight" else [w]
        _, _, xg = Layer(self.W, scale)._moe_backward(slots, [x], wb, [dy], lora[L0][block.XEXP])
        return {L0: {block.XEXP: xg[0]}}, {"logp": logp, "nll_sum": float(-logp.sum()), "cot": cot,
                                           "route_flips_recompute": 0}


def _init_lora(W, b_sd=0.15, seed=21):
    g = np.random.default_rng(seed)
    d = {}
    for e in EXPERTS:
        ms = W.expert(e)
        d[e] = {p: (mx.array((g.uniform(-1, 1, (m.m.shape[0], RANK)) / np.sqrt(m.m.shape[0])).astype(np.float32)),
                    mx.array((b_sd * g.standard_normal((RANK, m.m.shape[1]))).astype(np.float32)))
                for p, m in zip(block.XPROJ, ms)}
    return {L0: {block.XEXP: d}}


def _flat(lora):
    return T.lora_to_tensors(lora)


def _unflat(P):
    return T.tensors_to_lora(P, (L0,), (block.XEXP,))


def _written_loss(fm, groups, lora, scale, ref, lam=1.0, tau=0.05):
    tot = 0.0
    for g in groups:
        cs = [OB.code_c(fm.logprob(r, lora, scale), ref[R0.row_id(r)], r["code_span"]) for r in g]
        tot += sum(((cs[0] - c) - tau) ** 2 for c in cs[1:]) / (len(g) - 1) + lam * max(0.0, -cs[0])
    return tot


def _fd(fm_true, groups, lora, ref, grads, n_dirs=8, seed=0):
    P = _flat(lora)
    G = grads  # ipo_step_grads returns the flat {key: fp32} sum
    keys = sorted(k for k in P if k.endswith("lora_b") or k.endswith("lora_a"))
    g = np.random.default_rng(seed)
    errs, signs = [], []
    for _ in range(n_dirs):
        d = {k: g.standard_normal(P[k].shape).astype(np.float32) for k in keys}
        nrm = np.sqrt(sum(float(np.sum(v.astype(np.float64) ** 2)) for v in d.values()))
        d = {k: (v / nrm).astype(np.float32) for k, v in d.items()}
        an = sum(float(np.sum(G[k].astype(np.float64) * d[k])) for k in keys)
        best = None
        for e in (3e-3, 1e-2):
            up = _unflat({k: (P[k] + e * d[k] if k in d else P[k]) for k in P})
            dn = _unflat({k: (P[k] - e * d[k] if k in d else P[k]) for k in P})
            fd = (_written_loss(fm_true, groups, up, 2.0, ref) - _written_loss(fm_true, groups, dn, 2.0, ref)) / (2 * e)
            rel = abs(an - fd) / max(abs(fd), 1e-4)
            if best is None or rel < best[0]:
                best = (rel, fd)
        errs.append(best[0])
        signs.append(np.sign(an) == np.sign(best[1]))
    return float(np.median(errs)), float(max(errs)), all(signs)


def _setup(tmp, defect=None):
    groups = D._fixture_rows(tmp)
    fm = XexpModel(defect)
    lora = _init_lora(fm.W)
    ref = {R0.row_id(r): fm.logprob(r, lora, 0.0) for g in groups for r in g}
    return groups, fm, lora, ref


def test_xexp_fd_through_the_coupled_ipo_path(tmp_path):
    groups, fm, lora, ref = _setup(tmp_path)
    cs = [OB.code_c(fm.logprob(g[0], lora, 2.0), ref[R0.row_id(g[0])], g[0]["code_span"]) for g in groups]
    assert min(abs(c) for c in cs) > 1e-3, f"fixture must keep |c_p| off the anchor kink: {cs}"
    acc, toks, info, stop = R0.ipo_step_grads(fm, groups, lora, 2.0, ref, D._A(), {})
    assert stop is None and info["coupled"] == sum(len(g) for g in groups)
    med, mx_, signs = _fd(fm, groups, lora, ref, acc)
    assert med <= 1e-3 and signs, (med, mx_, signs)


@pytest.mark.parametrize("defect", ["global_sign", "no_route_weight", "wrong_partner"])
def test_xexp_coupled_planted_defects_go_red(tmp_path, monkeypatch, defect):
    groups, fm_true, lora, ref = _setup(tmp_path)
    fm = XexpModel(defect if defect != "wrong_partner" else None)
    if defect == "wrong_partner":
        orig, state = OB.group_terms, {"prev": None}

        def gt(c_p, c_ns, tau=0.05, lam=1.0):
            use = state["prev"] if state["prev"] is not None else c_p
            state["prev"] = c_p
            return orig(use, c_ns, tau, lam)
        monkeypatch.setattr(OB, "group_terms", gt)
    acc, _, _, stop = R0.ipo_step_grads(fm, groups, lora, 2.0, ref, D._A(), {})
    assert stop is None
    med, mx_, signs = _fd(fm_true, groups, lora, ref, acc)
    assert med > 1e-2 or not signs, f"planted {defect} not caught: median {med}, signs {signs}"
