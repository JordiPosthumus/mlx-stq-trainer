"""A trained DeepSeek-V4.1 decoder layer (consumer layers 21-39: ratio 1, no compressor, no engram), ported from the
spec (dsv41/block.py, attention.py, moe.py, sparse.py, hc.py at docs/SPEC_PIN), with the memory-bounded manual
backward (token-chunked segment VJPs, explicit evals; Finding C) and the spec's rounding placements.

Dtype policy (D13): activations bf16 at the spec's op boundaries, fp32 inside ops; STQ GEMMs true fp32 (D14).
LoRA (spec layout): lora_a [in, r], lora_b [r, out], y = (base_f32 + scale * (x @ a) @ b).astype(x.dtype).

Forward per row:   A1: hc_attn(h) -> (attn_pre, post, comb); x = rms_norm(hc_pre(h, pre_lag)); qr = rms_norm(LoRA(wq_a)(x));
                       q = rope(wq_b(qr)); window = fp8(rope(rms_norm(wkv(x))))     [indexer on L36 from (x, qr), taped]
                   core: sparse latent attention (window + selected shared_kv rows + sink)
                   A2: o = fp8(rope^-1(core)) -> grouped wo_a -> LoRA(wo_b) -> h_mid = hc_post(value, h, post, comb)
                   F1: hc_ffn(h_mid) -> (ffn_pre, post2, comb2); xf = rms_norm(hc_pre(h_mid, attn_pre))
                   MoE: routed (taped top-6, weights = gate.combine) + shared; moe_out = (routed_f32 + shared) -> bf16
                   F2: h_out = hc_post(moe_out, h_mid, post2, comb2); ffn_pre is the next layer's pre_lag.
Stored for the backward (spec TapedMoE): the bf16 moe_out, the taped route indices, the L36 selection.
Backward (spec rounding): MoE dx = (sum routed dx + shared dx + gate-path dx) in fp32, rounded ONCE to bf16 (moe.py
_backward); sparse-core window grads accumulate in fp32 and round once (sparse.py); bf16 tensors used twice get their
gradients summed in bf16 (torch autograd), e.g. h and h_mid.
"""
from __future__ import annotations

import time

import mlx.core as mx
import numpy as np

from . import stq
from .act_quant import quantize_activation
from .gate import DeepSeekGate
from .hc import HyperConnection, hc_post, hc_pre, rms_norm
from .rope import rope
from .sparse import core_backward, core_forward, indexer_query_weights, indexer_select
from .stq_linear import stq_base

STATS = {"evals": 0, "t_decode": 0.0, "t_read": 0.0, "bytes_read": 0, "route_flips_recompute": 0}


def ev(*xs):
    STATS["evals"] += 1
    mx.eval(*xs)


class STQ:
    """A decoded frozen STQ linear (M fp16 resident, suh/svh fp32): y = had(had(x*suh) @ M) * svh, fp32 inside."""

    def __init__(self, m, suh, svh):
        self.m, self.suh, self.svh = m, suh, svh

    def __call__(self, x):
        """Spec STQLinear: fp32 inside, rounded to x.dtype."""
        return stq_base(x, self.m, self.suh, self.svh).astype(x.dtype)

    def f32(self, x):
        return stq_base(x.astype(mx.float32), self.m, self.suh, self.svh)


def lora_apply(base: STQ, x, a, b, scale):
    z = (x.astype(mx.float32) @ a) @ b
    return (base.f32(x) + scale * z).astype(x.dtype)


class LayerWeights:
    def __init__(self, pack_dir, layer, config, trunk_dec, expert_dec):
        tsh = f"{pack_dir}/model-trunk-{layer}.safetensors"
        self.layer, self.config = layer, config

        def lin(base, bank=0):
            tr, su, sv = stq.read_stq_linear(tsh, f"layers.{layer}.{base}", bank)
            return STQ(stq.decode(mx.array(tr), trunk_dec), mx.array(su.astype(np.float32)),
                       mx.array(sv.astype(np.float32)))
        get = lambda n: stq.read_tensor(tsh, f"layers.{layer}.{n}")
        self.wq_a, self.wq_b, self.wkv, self.wo_b = (lin(f"attn.{n}") for n in ("wq_a", "wq_b", "wkv", "wo_b"))
        self.wo_a = [lin("attn.wo_a", g) for g in range(config["o_groups"])]
        self.w1, self.w3, self.w2 = (lin(f"ffn.shared_experts.{w}") for w in ("w1", "w3", "w2"))
        self.index_source = layer in config["index_source_layer_ids"]
        if self.index_source:
            self.iq_b = lin("attn.indexer.wq_b")
            self.idx_w = get("attn.indexer.weights_proj.weight").astype(mx.bfloat16)
        self.gate = DeepSeekGate(get("ffn.gate.weight").astype(mx.bfloat16), get("ffn.gate.bias"),
                                 top_k=config["num_experts_per_tok"], route_scale=config["routed_scaling_factor"])
        self.q_norm, self.kv_norm = get("attn.q_norm.weight"), get("attn.kv_norm.weight")
        self.attn_norm, self.ffn_norm, self.sink = get("attn_norm.weight"), get("ffn_norm.weight"), get("attn.attn_sink")
        self.hc_attn = HyperConnection(get("hc_attn_fn"), get("hc_attn_scale"), get("hc_attn_base"),
                                       hc_mult=config["hc_mult"], sinkhorn_iters=config["hc_sinkhorn_iters"],
                                       eps=config["hc_eps"])
        self.hc_ffn = HyperConnection(get("hc_ffn_fn"), get("hc_ffn_scale"), get("hc_ffn_base"),
                                      hc_mult=config["hc_mult"], sinkhorn_iters=config["hc_sinkhorn_iters"],
                                      eps=config["hc_eps"])
        self.banks_path = f"{pack_dir}/model-layer-{layer}.safetensors"
        self.group_sizes = stq.layer_group_sizes(self.banks_path, layer)
        self.expert_dec = expert_dec
        self.limit = float(config["swiglu_limit"])
        ev(*[a for t in (self.wq_a, self.wq_b, self.wkv, self.wo_b, self.w1, self.w3, self.w2, *self.wo_a)
             for a in (t.m,)])

    def expert(self, e):
        g, b = stq.expert_bank(self.group_sizes, e)
        t0 = time.perf_counter()
        raw = [stq.read_stq_linear(self.banks_path, f"model.layers.{self.layer}.mlp.switch_mlp.{p}.g{g}", b)
               for p in ("gate_proj", "up_proj", "down_proj")]
        STATS["t_read"] += time.perf_counter() - t0
        STATS["bytes_read"] += sum(t.nbytes + s.nbytes + v.nbytes for t, s, v in raw)
        t0 = time.perf_counter()
        ms = [STQ(stq.decode(mx.array(t), self.expert_dec), mx.array(s.astype(np.float32)),
                  mx.array(v.astype(np.float32))) for t, s, v in raw]
        ev(*[m.m for m in ms])
        STATS["t_decode"] += time.perf_counter() - t0
        return ms  # w1 (gate), w3 (up), w2 (down)


def swiglu_expert(x, w, ms, limit):
    """Spec DeepSeekExpert: gate/up outputs in x.dtype then fp32; where(<) clamp; hidden*w; cast; w2."""
    gate = ms[0](x).astype(mx.float32)
    up = ms[1](x).astype(mx.float32)
    if limit > 0:
        gate = mx.where(gate < limit, gate, limit)
        up = mx.clip(up, -limit, limit)
    hidden = (gate * mx.sigmoid(gate)) * up
    if w is not None:
        hidden = hidden * w
    return ms[2](hidden.astype(x.dtype))


# ---------- segments ----------
def A1(W, h, pre_lag, aq, bq, scale, start=0):
    c = W.config
    s = h.shape[0]
    attn_pre, post, comb = W.hc_attn(h)
    x = rms_norm(hc_pre(h, pre_lag), W.attn_norm, c["rms_norm_eps"])
    qr = rms_norm(lora_apply(W.wq_a, x, aq, bq, scale), W.q_norm, c["rms_norm_eps"])
    q = rope(W.wq_b(qr).reshape(s, c["num_attention_heads"], c["head_dim"]), c, start=start, compressed=True)
    window = quantize_activation(rope(rms_norm(W.wkv(x), W.kv_norm, c["rms_norm_eps"]), c, start=start,
                                      compressed=True), "fp8")
    return q, window, attn_pre, post, comb, x, qr


def A2(W, core_out, h, post, comb, ao, bo, scale, start=0):
    c = W.config
    s = core_out.shape[0]
    o = quantize_activation(rope(core_out, c, start=start, compressed=True, inverse=True).reshape(
        s, c["o_groups"], -1), "fp8")
    oa = mx.concatenate([W.wo_a[g](o[:, g]) for g in range(c["o_groups"])], axis=-1)
    return hc_post(lora_apply(W.wo_b, oa, ao, bo, scale), h, post, comb)


def F1(W, h_mid, attn_pre):
    ffn_pre, post2, comb2 = W.hc_ffn(h_mid)
    xf = rms_norm(hc_pre(h_mid, attn_pre), W.ffn_norm, W.config["rms_norm_eps"])
    return xf, ffn_pre, post2, comb2


def F2(moe_out, h_mid, post2, comb2):
    return hc_post(moe_out, h_mid, post2, comb2)


def shared_expert(W, xf):
    return swiglu_expert(xf, None, (W.w1, W.w3, W.w2), W.limit)


def gate_weights(W, xf, idx):
    return W.gate.combine(W.gate.scores(xf), idx)


def expert_slots(idx_np, n_exp):
    t, j = np.nonzero(idx_np >= 0)
    e = idx_np[t, j]
    order = np.lexsort((t, e))  # ascending expert, then token: the spec's route_plan order
    e, t, j = e[order], t[order], j[order]
    b = np.searchsorted(e, np.arange(n_exp + 1))
    return [(t[b[k]:b[k + 1]], j[b[k]:b[k + 1]]) for k in range(n_exp)]


# ---------- the layer ----------
class Layer:
    def __init__(self, W: LayerWeights, scale: float, query_chunk=16, token_chunk=1024, expert_chunk=8,
                 deterministic=True):
        self.W, self.scale, self.qc, self.tc, self.ec = W, scale, query_chunk, token_chunk, expert_chunk
        self.deterministic = deterministic  # P1.6: atomics-free sparse-core window grads
        self.n_exp = W.config["n_routed_experts"]

    def _attention_core(self, q, window, state, r):
        shared_kv, selected = state["shared_kv"][r], state["selected"][r]
        return core_forward(q, window, shared_kv, selected, self.W.sink, self.W.config["sliding_window"], self.qc)

    def forward(self, hs, pres, lora, state, select=True, taped_idx=None):
        """pass 1 over the step's rows (layer-major). state: per-row shared_kv, index_keys, candidates, selected
        (selected is (re)computed here on an index source unless select=False). taped_idx: per-row route indices to
        replay instead of re-selecting (the spec's TapedMoE replay; route weights are still recomputed for them).
        Returns (h_outs, ffn_pres, store)."""
        W, n = self.W, len(hs)
        aq, bq, ao, bo = lora
        xfs, mids, idxs, wts = [], [], [], []
        for r in range(n):
            q, window, attn_pre, post, comb, x, qr = A1(W, hs[r], pres[r], aq, bq, self.scale)
            ev(q, window)
            if W.index_source and select:
                query, iw = indexer_query_weights(x, qr, W.iq_b, W.idx_w, W.config)
                state["selected"][r] = indexer_select(query, iw, state["index_keys"][r], state["candidates"][r],
                                                      W.config, W.layer)
            core_out = self._attention_core(q, window, state, r)
            del q, window
            h_mid = A2(W, core_out, hs[r], post, comb, ao, bo, self.scale)
            xf, ffn_pre, post2, comb2 = F1(W, h_mid, attn_pre)
            idx = W.gate.select(W.gate.scores(xf)) if taped_idx is None else taped_idx[r]
            w = gate_weights(W, xf, idx)
            ev(h_mid, xf, ffn_pre, post2, comb2, idx, w)
            xfs.append(xf); mids.append((h_mid, post2, comb2, ffn_pre)); idxs.append(idx); wts.append(w)
        slots = [expert_slots(np.array(i), self.n_exp) for i in idxs]
        routed = self._moe_forward(slots, xfs, wts)
        outs, moe_outs = [], []
        for r in range(n):
            h_mid, post2, comb2, _ = mids[r]
            moe_out = (routed[r] + shared_expert(W, xfs[r]).astype(mx.float32)).astype(xfs[r].dtype)
            outs.append(F2(moe_out, h_mid, post2, comb2))
            ev(outs[-1], moe_out)
            moe_outs.append(moe_out)
        return outs, [m[3] for m in mids], {"moe_out": moe_outs, "idx": idxs, "w": wts, "slots": slots}

    def _moe_forward(self, slots, xs, ws):
        outs = [mx.zeros((x.shape[0], x.shape[1]), dtype=mx.float32) for x in xs]
        for k in range(self.n_exp):
            if not any(len(sl[k][0]) for sl in slots):
                continue
            ms = self.W.expert(k)
            for r, sl in enumerate(slots):
                tok, slot = sl[k]
                if len(tok):
                    ti = mx.array(tok.astype(np.int32))
                    wk = ws[r][ti, mx.array(slot.astype(np.int32))][:, None]
                    outs[r] = outs[r].at[ti].add(swiglu_expert(mx.take(xs[r], ti, axis=0), wk, ms,
                                                               self.W.limit).astype(mx.float32))
            if k % self.ec == self.ec - 1:
                ev(*outs)
        ev(*outs)
        return outs

    def _chunked_vjp(self, fn, prim, cots, param_idx=()):
        s = prim[0].shape[0]
        outs = [[] for _ in prim]
        for c0 in range(0, s, self.tc):
            c1 = min(s, c0 + self.tc)
            p_c = [p if i in param_idx else p[c0:c1] for i, p in enumerate(prim)]
            c_c = [c[c0:c1] for c in cots]
            _, g = mx.vjp(lambda *a, c0=c0: fn(c0, *a), p_c, c_c)
            ev(*g)
            for i, gi in enumerate(g):
                outs[i].append(gi)
        return [sum(o[1:], o[0]) if i in param_idx else mx.concatenate(o, axis=0) for i, o in enumerate(outs)]

    def backward(self, hs, pres, lora, state, store, d_out, d_pre_out):
        """pass 2 (low-memory manual chain). d_out: per-row bf16 cotangent of h_out; d_pre_out: per-row fp32
        cotangent of ffn_pre (None for the last layer before the head... the head's collapse supplies it).
        Returns (d h_in, d pre_lag, LoRA grads [daq, dbq, dao, dbo])."""
        W, n, sc = self.W, len(hs), self.scale
        aq, bq, ao, bo = lora
        ffn, part = [], []
        for r in range(n):  # recompute the FFN side; q/window/core are recomputed per row later
            q, window, attn_pre, post, comb, _, _ = A1(W, hs[r], pres[r], aq, bq, sc)
            ev(q, window)
            core_out = self._attention_core(q, window, state, r)
            del q, window
            h_mid = A2(W, core_out, hs[r], post, comb, ao, bo, sc)
            xf, _, post2, comb2 = F1(W, h_mid, attn_pre)
            idx2 = W.gate.select(W.gate.scores(xf))  # recompute must reproduce the taped routing (flip counter)
            ev(h_mid, xf, post2, comb2, attn_pre, idx2)
            STATS["route_flips_recompute"] += int(mx.any(idx2 != store["idx"][r], axis=-1).sum().item())
            del core_out
            ffn.append((attn_pre, h_mid, xf, post2, comb2))
            dmo, dhm_a, dp2, dc2 = self._chunked_vjp(lambda c0, a, b, c, d: F2(a, b, c, d),
                                                     [store["moe_out"][r], h_mid, post2, comb2], [d_out[r]])
            part.append((dmo, dhm_a, dp2, dc2))
        # MoE backward (spec _backward): dx_f32 = routed + shared + gate path, rounded once
        dx_routed, dws = self._moe_backward(store["slots"], [f[2] for f in ffn], store["w"], [p[0] for p in part])
        grads = [mx.zeros(a.shape, dtype=mx.float32) for a in lora]
        dh_in, dpre_in = [], []
        for r in range(n):
            attn_pre, h_mid, xf, post2, comb2 = ffn[r]
            dmo, dhm_a, dp2, dc2 = part[r]
            (dxs,) = self._chunked_vjp(lambda c0, a: shared_expert(W, a), [xf], [dmo])
            idx = store["idx"][r]
            (dxg,) = self._chunked_vjp(lambda c0, a: gate_weights(W, a, idx[c0:c0 + a.shape[0]]), [xf], [dws[r]])
            dxf = (dx_routed[r] + dxs.astype(mx.float32) + dxg.astype(mx.float32)).astype(xf.dtype)
            dpo = d_pre_out[r] if d_pre_out is not None else mx.zeros(attn_pre.shape, dtype=mx.float32)
            dhm_b, dattn_pre = self._chunked_vjp(lambda c0, hm, ap: F1(W, hm, ap), [h_mid, attn_pre],
                                                 [dxf, dpo, dp2, dc2])
            dhm = dhm_a + dhm_b  # bf16 + bf16 (torch autograd sums bf16 grads in bf16)
            ev(dhm, dattn_pre)
            q, window, _, post, comb, _, _ = A1(W, hs[r], pres[r], aq, bq, sc)  # recompute the attention side
            ev(q, window, post, comb)
            core_out = self._attention_core(q, window, state, r)
            dcore, dh_a, dpost, dcomb, dao, dbo = self._chunked_vjp(
                lambda c0, oo, hh, pp, cc, a_, b_: A2(W, oo, hh, pp, cc, a_, b_, sc, start=c0),
                [core_out, hs[r], post, comb, ao, bo], [dhm], param_idx=(4, 5))
            del core_out
            dq, dwin = core_backward(dcore, q, window, state["shared_kv"][r], state["selected"][r], W.sink,
                                     W.config["sliding_window"], self.qc, deterministic=self.deterministic)
            del q, window
            dh_b, dpre_lag, daq, dbq = self._chunked_vjp(
                lambda c0, hh, pl, a_, b_: A1(W, hh, pl, a_, b_, sc, start=c0)[:5],
                [hs[r], pres[r], aq, bq], [dq, dwin, dattn_pre, dpost, dcomb], param_idx=(2, 3))
            dh_in.append(dh_a + dh_b)
            dpre_in.append(dpre_lag)
            grads = [grads[0] + daq, grads[1] + dbq, grads[2] + dao, grads[3] + dbo]
            ev(*grads, dh_in[-1], dpre_in[-1])
        return dh_in, dpre_in, grads

    def _moe_backward(self, slots, xs, ws, cots):
        dxs = [mx.zeros(x.shape, dtype=mx.float32) for x in xs]
        dws = [mx.zeros(w.shape, dtype=mx.float32) for w in ws]
        for k in range(self.n_exp):
            if not any(len(sl[k][0]) for sl in slots):
                continue
            ms = self.W.expert(k)
            for r, sl in enumerate(slots):
                tok, slot = sl[k]
                if len(tok):
                    ti, si = mx.array(tok.astype(np.int32)), mx.array(slot.astype(np.int32))
                    wk = ws[r][ti, si][:, None]
                    _, (di, dr) = mx.vjp(lambda z, w_: swiglu_expert(z, w_, ms, self.W.limit),
                                         [mx.take(xs[r], ti, axis=0), wk], [mx.take(cots[r], ti, axis=0)])
                    dxs[r] = dxs[r].at[ti].add(di.astype(mx.float32))
                    dws[r] = dws[r].at[ti, si].add(dr[:, 0].astype(mx.float32))
            if k % self.ec == self.ec - 1:
                ev(*dxs, *dws)
        ev(*dxs, *dws)
        return dxs, dws
