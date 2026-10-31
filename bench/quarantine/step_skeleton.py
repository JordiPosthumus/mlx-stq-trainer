"""R2/R3 vehicle: a full C0r16-style training step skeleton over layers 36-39 + head, with every resident counted.

Faithful to the spec where it matters for memory and gradient flow:
- dtype policy D13 (POLICY="bf16"): fp32 math inside ops, bf16 storage at op boundaries (h, q, kv, o, h_mid, xf, out);
  POLICY="fp32" keeps everything fp32 (exactness tests);
- spec hyper-connections (src/exl3_mlx/hc.py: lagged pre into the attention norm, the attention-site pre into the FFN
  norm, per-segment scales, transposed comb, Sinkhorn order) and the spec gate (src/exl3_mlx/gate.py: stable top-6,
  route weights differentiable through combine);
- routed expert as the spec: hidden = silu(min(g,10))*clip(u)*w_k, cast to storage dtype, then w2; routed_sum in fp32;
  moe_out = (routed_sum + shared) rounded once;
- the head: STQ head decoded to a dense bf16 [129280, 5120] matrix (spec: "rounded to bf16"), chunked target-only CE.
Approximations (cost-neutral; P1.3 ports them): rope without the YaRN ramp / f64 table; no fp8/fp4 activation round
trips; indexer scores over all visible positions (= the candidate set at these lengths) with stable top-512.

Schedule (layer-major over the step's rows):
  pass 1: per layer, per row A1 -> core -> A2 -> F1, then the MoE across rows (each expert decoded once; per-row
          GEMMs), then per row F2. Stored per layer per row: the layer input (h, pre_lag) and the bf16 moe_out (spec TapedMoE).
  head:   collapse + chunked CE forward/backward per row -> d h_39, d pre_39.
  pass 2: per layer in reverse: recompute A1/core/A2/F1 per row, F2-VJP on the STORED bf16 moe_out + shared-expert VJP, MoE backward
          across rows (decode once; per-row VJP gives dx AND d route weights), F1-VJP (incl. the gate path), A2-VJP,
          chunked core backward, A1-VJP -> d h_in, d pre_lag, LoRA grads.
Every segment VJP runs outside any MLX transform; evals are explicit (Finding C).

  python bench/quarantine/step_skeleton.py --pack <dir> --entries <dir> --out <json> --rows 5914,5600 [--policy bf16]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
import benchlib  # noqa: E402
from exl3_mlx import stq  # noqa: E402
from exl3_mlx.gate import DeepSeekGate, stable_topk_desc  # noqa: E402
from exl3_mlx.hc import HyperConnection, final_collapse, hc_post, hc_pre, rms_norm  # noqa: E402
from exl3_mlx.stq_linear import stq_base  # noqa: E402

H_DIM, HC, HEADS, HEAD_D, ROPE_D = 5120, 4, 64, 512, 64
Q_RANK, O_GROUPS, O_RANK = 1280, 8, 1024
IDX_HEADS, IDX_D, IDX_TOPK, WINDOW = 32, 128, 512, 128
N_EXP, TOPK = 384, 6
LIMIT = 10.0
SD = mx.bfloat16  # storage dtype (set by --policy)
STATS = {"evals": 0, "bytes_read": 0, "t_decode": 0.0, "t_routed": 0.0, "t_read": 0.0}
MEM = []


def ev(*xs):
    STATS["evals"] += 1
    mx.eval(*xs)


def _vm():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    d = {}
    for ln in out.splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            v = v.strip().rstrip(".")
            if v.isdigit():
                d[k.strip()] = int(v)
    return {"swapins": d.get("Swapins", 0), "swapouts": d.get("Swapouts", 0),
            "pageouts": d.get("Pageouts", 0), "compressed": d.get("Pages occupied by compressor", 0)}


def _footprint_gb():
    """phys_footprint of this process (`footprint -p`), the number macOS uses for memory pressure (N4)."""
    out = subprocess.run(["footprint", "-p", str(os.getpid())], capture_output=True, text=True).stdout
    for ln in out.splitlines():
        if "Footprint:" in ln:
            v = ln.split("Footprint:")[1].split()
            n, unit = float(v[0]), v[1]
            return n * {"KB": 1e3, "MB": 1e6, "GB": 1e9}.get(unit, 1) / 1e9
    return None


def _sysctl(name):
    r = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True).stdout.strip()
    return int(r) if r.isdigit() else r


def mark(phase):
    v = _vm()
    MEM.append({"phase": phase, "t": time.time(), "active_gb": mx.get_active_memory() / 1e9,
                "peak_gb": mx.get_peak_memory() / 1e9, "cache_gb": mx.get_cache_memory() / 1e9, **v,
                "compressor_gb": v["compressed"] * 16384 / 1e9, "phys_footprint_gb": _footprint_gb(),
                "memorystatus_level": _sysctl("kern.memorystatus_level"),
                "vm_pressure_level": _sysctl("kern.memorystatus_vm_pressure_level"), "load1": benchlib.load1()})


def bf16_tensor(path, name):
    a = stq.st_read(path, name)
    t = stq.st_header(path)[1][name]
    if t["dtype"] == "BF16":
        a = (a.astype(np.uint32) << 16).view(np.float32)
    return mx.array(a.reshape(t["shape"]).astype(np.float32))


# ---------- weights ----------
class Trunk:
    def __init__(self, tshard, dec, layer):
        def lin(base, bank=0):
            tr, su, sv = stq.read_stq_linear(tshard, f"layers.{layer}.{base}", bank)
            STATS["bytes_read"] += tr.nbytes + su.nbytes + sv.nbytes
            return (stq.decode(mx.array(tr), dec), mx.array(su.astype(np.float32)), mx.array(sv.astype(np.float32)))
        get = lambda n: bf16_tensor(tshard, f"layers.{layer}.{n}")
        self.layer = layer
        self.wq_a, self.wq_b, self.wkv, self.wo_b = (lin(f"attn.{n}") for n in ("wq_a", "wq_b", "wkv", "wo_b"))
        self.wo_a = [lin("attn.wo_a", g) for g in range(O_GROUPS)]
        self.w1, self.w3, self.w2 = (lin(f"ffn.shared_experts.{w}") for w in ("w1", "w3", "w2"))
        self.iq_b = lin("attn.indexer.wq_b") if layer == 36 else None
        self.idx_w = get("attn.indexer.weights_proj.weight") if layer == 36 else None
        self.gate = DeepSeekGate(get("ffn.gate.weight"), get("ffn.gate.bias"))
        self.q_norm, self.kv_norm = get("attn.q_norm.weight"), get("attn.kv_norm.weight")
        self.attn_norm, self.ffn_norm, self.sink = get("attn_norm.weight"), get("ffn_norm.weight"), get("attn.attn_sink")
        self.hc_attn = HyperConnection(get("hc_attn_fn"), get("hc_attn_scale"), get("hc_attn_base"))
        self.hc_ffn = HyperConnection(get("hc_ffn_fn"), get("hc_ffn_scale"), get("hc_ffn_base"))
        ev(*[a for t in (self.wq_a, self.wq_b, self.wkv, self.wo_b, self.w1, self.w3, self.w2) for a in t],
           *[a for t in self.wo_a for a in t])


class Banks:
    def __init__(self, lshard, dec, layer, only=None):
        self.path, self.dec, self.layer = lshard, dec, layer
        self.sizes = stq.layer_group_sizes(lshard, layer)
        self.only = only  # restrict to a set of experts (tests)

    def decoded(self, expert):
        g, b = stq.expert_bank(self.sizes, expert)
        t0 = time.perf_counter()
        raw = []
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tr, su, sv = stq.read_stq_linear(self.path, f"model.layers.{self.layer}.mlp.switch_mlp.{proj}.g{g}", b)
            STATS["bytes_read"] += tr.nbytes + su.nbytes + sv.nbytes
            raw.append((tr, su, sv))
        STATS["t_read"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        ms = [(stq.decode(mx.array(tr), self.dec), mx.array(su.astype(np.float32)), mx.array(sv.astype(np.float32)))
              for tr, su, sv in raw]
        ev(*[m[0] for m in ms])
        STATS["t_decode"] += time.perf_counter() - t0
        return ms


def lin(x, t):
    return stq_base(x, t[0], t[1], t[2])  # fp32 inside, cast to x.dtype (spec exl3_base)


def lora_lin(x, t, a, b, scale):
    base = stq_base(x.astype(mx.float32), t[0], t[1], t[2])  # unrounded fp32 base
    delta = (x.astype(mx.float32) @ a.T) @ b.T * scale
    return (base + delta).astype(x.dtype)  # rounded once (sushi contract, D3)


def rope(x, pos):
    d = ROPE_D
    f = 1.0 / (160000.0 ** (mx.arange(0, d, 2, dtype=mx.float32) / d))
    ang = pos[:, None].astype(mx.float32) * f[None]
    c, s_ = mx.cos(ang), mx.sin(ang)
    xf = x.astype(mx.float32)
    r = xf[..., -d:].reshape(*x.shape[:-1], d // 2, 2)
    shape = (x.shape[0],) + (1,) * (x.ndim - 2) + (d // 2,)
    c, s_ = c.reshape(shape), s_.reshape(shape)
    rot = mx.stack([r[..., 0] * c - r[..., 1] * s_, r[..., 0] * s_ + r[..., 1] * c], axis=-1).reshape(*x.shape[:-1], d)
    return mx.concatenate([xf[..., :-d], rot], axis=-1).astype(x.dtype)


def expert(x, w, ms):
    """Spec DeepSeekExpert: route weight applied to the hidden, hidden cast to storage dtype before w2."""
    g = lin(x, ms[0]).astype(mx.float32)
    u = lin(x, ms[1]).astype(mx.float32)
    g = mx.where(g < LIMIT, g, LIMIT)
    u = mx.clip(u, -LIMIT, LIMIT)
    hidden = (g * mx.sigmoid(g)) * u * w[:, None]
    return lin(hidden.astype(x.dtype), ms[2])


# ---------- segments ----------
def A1(h, pre_lag, aq, bq, tr, scale, pos0=0):
    s = h.shape[0]
    attn_pre, post, comb = tr.hc_attn(h)
    x = rms_norm(hc_pre(h, pre_lag), tr.attn_norm)
    qr = rms_norm(lora_lin(x, tr.wq_a, aq, bq, scale), tr.q_norm)
    pos = mx.arange(pos0, pos0 + s)
    q = rope(lin(qr, tr.wq_b).reshape(s, HEADS, HEAD_D), pos)
    kv = rope(rms_norm(lin(x, tr.wkv), tr.kv_norm), pos)
    return q, kv, attn_pre, post, comb


def A2(o, h, post, comb, ao, bo, tr, scale, pos0=0):
    s = o.shape[0]
    oq = rope(o, -mx.arange(pos0, pos0 + s)).reshape(s, O_GROUPS, (HEADS // O_GROUPS) * HEAD_D)
    oa = mx.concatenate([lin(oq[:, g], tr.wo_a[g]) for g in range(O_GROUPS)], axis=-1)
    return hc_post(lora_lin(oa, tr.wo_b, ao, bo, scale), h, post, comb)


def F1(h_mid, attn_pre, idx, tr):
    ffn_pre, post2, comb2 = tr.hc_ffn(h_mid)
    xf = rms_norm(hc_pre(h_mid, attn_pre), tr.ffn_norm)
    return xf, ffn_pre, post2, comb2, tr.gate.combine(tr.gate.scores(xf), idx)


def shared_expert(xf, tr):
    g = lin(xf, tr.w1).astype(mx.float32)
    u = lin(xf, tr.w3).astype(mx.float32)
    g = mx.where(g < LIMIT, g, LIMIT)
    return lin(((g * mx.sigmoid(g)) * mx.clip(u, -LIMIT, LIMIT)).astype(xf.dtype), tr.w2)


def F2m(moe_out, h_mid, post2, comb2):
    """The ffn hc_post on the STORED bf16 moe_out (spec TapedMoE replay): all the F2 VJP needs."""
    return hc_post(moe_out, h_mid, post2, comb2)


def F2(xf, routed_sum, h_mid, post2, comb2, tr):
    """Reference composition (tests): moe_out = (routed_sum + shared) rounded once, then hc_post."""
    g = lin(xf, tr.w1).astype(mx.float32)
    u = lin(xf, tr.w3).astype(mx.float32)
    g = mx.where(g < LIMIT, g, LIMIT)
    shared = lin(((g * mx.sigmoid(g)) * mx.clip(u, -LIMIT, LIMIT)).astype(xf.dtype), tr.w2)
    moe_out = (routed_sum + shared.astype(mx.float32)).astype(xf.dtype)
    return hc_post(moe_out, h_mid, post2, comb2)


def _core_chunk(q, kv, comp, sel, sink, q0):
    qc = q.shape[0]
    pos = mx.arange(q0, q0 + qc)
    widx = pos[:, None] - mx.arange(WINDOW - 1, -1, -1)[None]
    keys = mx.concatenate([mx.take(kv, mx.maximum(widx, 0), axis=0),
                           mx.take(comp, mx.maximum(sel, 0), axis=0)], axis=1).astype(mx.float32)
    valid = mx.concatenate([widx >= 0, sel >= 0], axis=1)
    sc = (q.astype(mx.float32) @ keys.transpose(0, 2, 1)) / math.sqrt(HEAD_D)
    sc = mx.where(valid[:, None, :], sc, -mx.inf)
    m = mx.maximum(sc.max(axis=-1, keepdims=True), sink[None, :, None])
    e = mx.exp(sc - m)
    den = e.sum(axis=-1, keepdims=True) + mx.exp(sink[None, :, None] - m)
    return ((e / den) @ keys).astype(q.dtype)


def core_fwd(q, kv, comp, sel, sink, chunk):
    outs = []
    for i in range(0, q.shape[0], chunk):
        outs.append(_core_chunk(q[i:i + chunk], kv, comp, sel[i:i + chunk], sink, i))
        ev(outs[-1])
    return mx.concatenate(outs, axis=0)


def core_bwd(q, kv, comp, sel, sink, cot, chunk):
    dq, dkv = [], mx.zeros(kv.shape, dtype=mx.float32)
    for i in range(0, q.shape[0], chunk):
        _, (dqq, dkk) = mx.vjp(lambda qq, kk, i=i: _core_chunk(qq, kk, comp, sel[i:i + chunk], sink, i),
                               [q[i:i + chunk], kv], [cot[i:i + chunk]])
        dkv = dkv + dkk.astype(mx.float32)
        dq.append(dqq)
        ev(dq[-1], dkv)
    return mx.concatenate(dq, axis=0), dkv.astype(kv.dtype)


def indexer_select(h, pre_lag, aq, bq, tr, scale, keys, chunk=256):
    x = rms_norm(hc_pre(h, pre_lag), tr.attn_norm)
    qr = rms_norm(lora_lin(x, tr.wq_a, aq, bq, scale), tr.q_norm)
    qi = lin(qr, tr.iq_b).astype(mx.float32).reshape(-1, IDX_HEADS, IDX_D)
    w = x.astype(mx.float32) @ tr.idx_w.T
    s = h.shape[0]
    k32 = keys.astype(mx.float32)
    sels = []
    for i in range(0, s, chunk):
        q = qi[i:i + chunk]
        sc = (q.reshape(-1, IDX_D) @ k32.T).reshape(q.shape[0], IDX_HEADS, s)
        sc = (mx.maximum(sc, 0) * w[i:i + chunk, :, None]).sum(axis=1)
        pos = mx.arange(i, i + q.shape[0])
        sc = mx.where(mx.arange(s)[None] <= pos[:, None], sc, -mx.inf)
        k = min(IDX_TOPK, s)
        top = stable_topk_desc(sc, k).astype(mx.int32)
        ok = mx.take_along_axis(sc, top, axis=-1) > -mx.inf
        sels.append(mx.where(ok, top, mx.array(-1, dtype=mx.int32)))
        ev(sels[-1])
    return mx.concatenate(sels, axis=0)


# ---------- routed MoE (manual, layer-major) ----------
def expert_slots(idx_np):
    """For one row: per expert k, (token ids, slot ids) where the taped top-6 picked k."""
    t, j = np.nonzero(idx_np >= 0)
    e = idx_np[t, j]
    order = np.argsort(e, kind="stable")
    e, t, j = e[order], t[order], j[order]
    b = np.searchsorted(e, np.arange(N_EXP + 1))
    return [(t[b[k]:b[k + 1]], j[b[k]:b[k + 1]]) for k in range(N_EXP)]


def moe_fwd(banks, slots, xs, ws, chunk_experts=8):
    outs = [mx.zeros((x.shape[0], H_DIM), dtype=mx.float32) for x in xs]
    for k in range(N_EXP):
        if not any(len(sl[k][0]) for sl in slots):
            continue
        ms = banks.decoded(k)
        t0 = time.perf_counter()
        for r, sl in enumerate(slots):
            tok, slot = sl[k]
            if len(tok):
                ti = mx.array(tok.astype(np.int32))
                wk = ws[r][ti, mx.array(slot.astype(np.int32))]
                outs[r] = outs[r].at[ti].add(expert(mx.take(xs[r], ti, axis=0), wk, ms).astype(mx.float32))
        if k % chunk_experts == chunk_experts - 1:
            ev(*outs)
        STATS["t_routed"] += time.perf_counter() - t0
    ev(*outs)
    return outs


def moe_bwd(banks, slots, xs, ws, cots, chunk_experts=8):
    """Returns per row d xf (through the experts) and d route weights [S, 6]."""
    dxs = [mx.zeros(x.shape, dtype=mx.float32) for x in xs]
    dws = [mx.zeros(w.shape, dtype=mx.float32) for w in ws]
    for k in range(N_EXP):
        if not any(len(sl[k][0]) for sl in slots):
            continue
        ms = banks.decoded(k)
        t0 = time.perf_counter()
        for r, sl in enumerate(slots):
            tok, slot = sl[k]
            if len(tok):
                ti, si = mx.array(tok.astype(np.int32)), mx.array(slot.astype(np.int32))
                wk = ws[r][ti, si]
                cot = mx.take(cots[r], ti, axis=0).astype(mx.float32)
                _, (dx, dw) = mx.vjp(lambda z, w: expert(z, w, ms).astype(mx.float32),
                                     [mx.take(xs[r], ti, axis=0), wk], [cot])
                dxs[r] = dxs[r].at[ti].add(dx.astype(mx.float32))
                dws[r] = dws[r].at[ti, si].add(dw)
        if k % chunk_experts == chunk_experts - 1:
            ev(*dxs, *dws)
        STATS["t_routed"] += time.perf_counter() - t0
    ev(*dxs, *dws)
    return dxs, dws


# ---------- one layer: pass 1 and pass 2 ----------
class LayerRun:
    def __init__(self, tr, banks, comps, sels, scale, chunk):
        self.tr, self.banks, self.comps, self.sels, self.scale, self.chunk = tr, banks, comps, sels, scale, chunk

    def forward(self, hs, pres, ad, idxs=None):
        """pass 1 over rows. idxs: taped top-6 per row (computed here if None). Returns outs, ffn_pres, store."""
        tr, n = self.tr, len(hs)
        A, mids, xfs, wsl, idx_out = [], [], [], [], []
        for r in range(n):
            q, kv, attn_pre, post, comb = A1(hs[r], pres[r], ad[0], ad[1], tr, self.scale)
            ev(q, kv)
            o = core_fwd(q, kv, self.comps[r], self.sels[r], tr.sink, self.chunk)
            h_mid = A2(o, hs[r], post, comb, ad[2], ad[3], tr, self.scale)
            if idxs is None:
                xf0 = rms_norm(hc_pre(h_mid, attn_pre), tr.ffn_norm)
                idx = tr.gate.select(tr.gate.scores(xf0))
            else:
                idx = idxs[r]
            xf, ffn_pre, post2, comb2, w = F1(h_mid, attn_pre, idx, tr)
            ev(h_mid, xf, ffn_pre, post2, comb2, w, idx)
            mids.append((h_mid, post2, comb2, ffn_pre))
            xfs.append(xf)
            wsl.append(w)
            idx_out.append(idx)
        slots = [expert_slots(np.array(i)) for i in idx_out]
        routed = moe_fwd(self.banks, slots, xfs, wsl)
        outs, moe_outs = [], []
        for r in range(n):
            h_mid, post2, comb2, _ = mids[r]
            moe_out = (routed[r] + shared_expert(xfs[r], tr).astype(mx.float32)).astype(xfs[r].dtype)
            outs.append(F2m(moe_out, h_mid, post2, comb2))
            ev(outs[-1], moe_out)
            moe_outs.append(moe_out)
        del routed
        return outs, [m[3] for m in mids], {"moe_out": moe_outs, "idx": idx_out, "slots": slots}

    def backward_lowmem(self, hs, pres, ad, store, d_out, d_pre_out, tc=1024):
        """Same math as backward(); memory-bounded: (1) every token-local segment VJP (A1, A2, F1, F2) runs in token
        chunks of `tc` with an eval per chunk; (2) only the FFN-side activations of all rows live across the MoE
        backward; q/kv/o are recomputed per row afterwards (one extra A1 + core forward per row)."""
        tr, n, sc = self.tr, len(hs), self.scale

        def chunked_vjp(fn, prim, cots, param_idx=()):
            s = prim[0].shape[0]
            outs = [[] for _ in prim]
            for c0 in range(0, s, tc):
                c1 = min(s, c0 + tc)
                p_c = [p if i in param_idx else p[c0:c1] for i, p in enumerate(prim)]
                c_c = [c[c0:c1] for c in cots]
                _, g = mx.vjp(lambda *a: fn(c0, *a), p_c, c_c)
                ev(*g)
                for i, gi in enumerate(g):
                    outs[i].append(gi)
            return [sum(o[1:], o[0]) if i in param_idx else mx.concatenate(o, axis=0) for i, o in enumerate(outs)]

        ffn, part = [], []
        for r in range(n):
            q, kv, attn_pre, post, comb = A1(hs[r], pres[r], ad[0], ad[1], tr, sc)
            ev(q, kv)
            o = core_fwd(q, kv, self.comps[r], self.sels[r], tr.sink, self.chunk)
            h_mid = A2(o, hs[r], post, comb, ad[2], ad[3], tr, sc)
            xf, ffn_pre, post2, comb2, w = F1(h_mid, attn_pre, store["idx"][r], tr)
            ev(h_mid, xf, post2, comb2, w, attn_pre)
            del q, kv, o
            ffn.append((attn_pre, h_mid, xf, post2, comb2, w))
            dmo, dhm_a, dp2, dc2 = chunked_vjp(
                lambda c0, a, c, d, e: F2m(a, c, d, e), [store["moe_out"][r], h_mid, post2, comb2], [d_out[r]])
            (dxf_s,) = chunked_vjp(lambda c0, a: shared_expert(a, tr), [xf], [dmo])
            part.append((dxf_s, dmo.astype(mx.float32), dhm_a, dp2, dc2))
        dxf_moe, dws = moe_bwd(self.banks, store["slots"], [f[2] for f in ffn], [f[5] for f in ffn],
                               [p[1] for p in part])
        grads = [mx.zeros(a.shape) for a in ad]
        dh_in, dpre_in = [], []
        for r in range(n):
            attn_pre, h_mid, xf, post2, comb2, w = ffn[r]
            dxf_s, _, dhm_a, dp2, dc2 = part[r]
            dxf = (dxf_s.astype(mx.float32) + dxf_moe[r]).astype(xf.dtype)
            dpo = d_pre_out[r] if d_pre_out is not None else mx.zeros(attn_pre.shape, dtype=mx.float32)
            idx = store["idx"][r]
            dhm_b, dattn_pre_f = chunked_vjp(
                lambda c0, hm, ap: F1(hm, ap, idx[c0:c0 + hm.shape[0]], tr), [h_mid, attn_pre],
                [dxf, dpo, dp2, dc2, dws[r]])
            dhm = (dhm_a.astype(mx.float32) + dhm_b.astype(mx.float32)).astype(h_mid.dtype)
            ev(dhm, dattn_pre_f)
            q, kv, _, post, comb = A1(hs[r], pres[r], ad[0], ad[1], tr, sc)  # recompute the attention side
            ev(q, kv, post, comb)
            o = core_fwd(q, kv, self.comps[r], self.sels[r], tr.sink, self.chunk)
            do, dh_a, dpost, dcomb, dao, dbo = chunked_vjp(
                lambda c0, oo, hh, pp, cc, aa, bb: A2(oo, hh, pp, cc, aa, bb, tr, sc, pos0=c0),
                [o, hs[r], post, comb, ad[2], ad[3]], [dhm], param_idx=(4, 5))
            del o
            dq, dkv = core_bwd(q, kv, self.comps[r], self.sels[r], tr.sink, do, self.chunk)
            del q, kv
            dh_b, dpre_lag, daq, dbq = chunked_vjp(
                lambda c0, hh, pl, aa, bb: A1(hh, pl, aa, bb, tr, sc, pos0=c0),
                [hs[r], pres[r], ad[0], ad[1]], [dq, dkv, dattn_pre_f, dpost, dcomb], param_idx=(2, 3))
            dh_in.append((dh_a.astype(mx.float32) + dh_b.astype(mx.float32)).astype(hs[r].dtype))
            dpre_in.append(dpre_lag)
            grads = [grads[0] + daq, grads[1] + dbq, grads[2] + dao, grads[3] + dbo]
            ev(*grads, dh_in[-1], dpre_in[-1])
        return dh_in, dpre_in, grads

    def backward(self, hs, pres, ad, store, d_out, d_pre_out):
        """pass 2 over rows: recompute, then the manual VJP chain. Returns d h_in, d pre_in, LoRA grads."""
        tr, n, sc = self.tr, len(hs), self.scale
        rec, part = [], []
        for r in range(n):
            q, kv, attn_pre, post, comb = A1(hs[r], pres[r], ad[0], ad[1], tr, sc)
            ev(q, kv)
            o = core_fwd(q, kv, self.comps[r], self.sels[r], tr.sink, self.chunk)
            h_mid = A2(o, hs[r], post, comb, ad[2], ad[3], tr, sc)
            xf, ffn_pre, post2, comb2, w = F1(h_mid, attn_pre, store["idx"][r], tr)
            ev(h_mid, xf, post2, comb2, w)
            rec.append((q, kv, attn_pre, post, comb, o, h_mid, xf, post2, comb2, w))
            _, (dmo, dhm_a, dp2, dc2) = mx.vjp(  # R3a/N4d: the STORED bf16 moe_out (spec TapedMoE)
                lambda a, c, d, e: F2m(a, c, d, e), [store["moe_out"][r], h_mid, post2, comb2], [d_out[r]])
            _, (dxf_s,) = mx.vjp(lambda a: shared_expert(a, tr), [xf], [dmo])
            ev(dxf_s, dmo, dhm_a, dp2, dc2)
            part.append((dxf_s, dmo.astype(mx.float32), dhm_a, dp2, dc2))
        dxf_moe, dws = moe_bwd(self.banks, store["slots"], [x[7] for x in rec], [x[10] for x in rec],
                               [p[1] for p in part])
        grads = [mx.zeros(a.shape) for a in ad]
        dh_in, dpre_in = [], []
        for r in range(n):
            q, kv, attn_pre, post, comb, o, h_mid, xf, post2, comb2, w = rec[r]
            dxf_s, _, dhm_a, dp2, dc2 = part[r]
            dxf = (dxf_s.astype(mx.float32) + dxf_moe[r]).astype(xf.dtype)
            dpo = d_pre_out[r] if d_pre_out is not None else mx.zeros(rec[r][2].shape, dtype=mx.float32)
            _, (dhm_b, dattn_pre_f) = mx.vjp(  # R3b: the route-weight gradient flows through gate.combine(scores(xf))
                lambda hm, ap: F1(hm, ap, store["idx"][r], tr), [h_mid, attn_pre], [dxf, dpo, dp2, dc2, dws[r]])
            dhm = (dhm_a.astype(mx.float32) + dhm_b.astype(mx.float32)).astype(h_mid.dtype)
            ev(dhm, dattn_pre_f)
            _, (do, dh_a, dpost, dcomb, dao, dbo) = mx.vjp(
                lambda oo, hh, pp, cc, aa, bb: A2(oo, hh, pp, cc, aa, bb, tr, sc),
                [o, hs[r], post, comb, ad[2], ad[3]], [dhm])
            ev(do, dh_a, dpost, dcomb, dao, dbo)
            dq, dkv = core_bwd(q, kv, self.comps[r], self.sels[r], tr.sink, do, self.chunk)
            _, (dh_b, dpre_lag, daq, dbq) = mx.vjp(
                lambda hh, pl, aa, bb: A1(hh, pl, aa, bb, tr, sc),
                [hs[r], pres[r], ad[0], ad[1]], [dq, dkv, dattn_pre_f, dpost, dcomb])
            ev(dh_b, dpre_lag, daq, dbq)
            dh_in.append((dh_a.astype(mx.float32) + dh_b.astype(mx.float32)).astype(hs[r].dtype))
            dpre_in.append(dpre_lag)
            grads = [grads[0] + daq, grads[1] + dbq, grads[2] + dao, grads[3] + dbo]
            ev(*grads, dh_in[-1], dpre_in[-1])
        return dh_in, dpre_in, grads


# ---------- head: chunked target-only CE ----------
def head_dense(gshard, trunk_dec, chunk_cols=8192):
    tr, su, sv = stq.read_stq_linear(gshard, "head", 0)
    m = stq.decode(mx.array(tr), trunk_dec)  # [5120, 129280] fp16
    ev(m)
    suh, svh = mx.array(su.astype(np.float32)), mx.array(sv.astype(np.float32))
    eye_rows = []
    # dense W^T = diag(suh) H M H diag(svh), built column-block by column-block, stored bf16 [129280, 5120]
    k = m.shape[0]
    for c0 in range(0, m.shape[1], chunk_cols):
        blk = m[:, c0:c0 + chunk_cols].astype(mx.float32)  # [5120, c]
        blk = stq.hadamard128(blk.T).T  # rows (input side) Hadamard
        blk = stq.hadamard128(blk) if blk.shape[1] % 128 == 0 else blk
        wt = (blk * suh[:, None] * svh[None, c0:c0 + chunk_cols]).T.astype(mx.bfloat16)  # [c, 5120]
        ev(wt)
        eye_rows.append(wt)
    del m
    return mx.concatenate(eye_rows, axis=0)


def ce_fwd_bwd(hidden, targets, sup_mask, head, chunk=256, scale=1.0):
    """Target-only CE over supervised positions; returns (nll_sum, d(scale * nll_sum)/d hidden).
    D19: the caller passes scale = 1 / (n_r * R) so the step loss is the mean over rows of each row's per-token mean."""
    pos = np.nonzero(sup_mask)[0]
    dh = mx.zeros(hidden.shape, dtype=mx.float32)
    nll = 0.0
    for i in range(0, len(pos), chunk):
        p = mx.array(pos[i:i + chunk].astype(np.int32))
        x = mx.take(hidden, p, axis=0).astype(mx.bfloat16)
        logits = (x @ head.T).astype(mx.float32)  # bf16 GEMM (fp32 accum), widened
        lse = mx.logsumexp(logits, axis=-1)
        t = mx.array(targets[pos[i:i + chunk]].astype(np.int32))
        tl = mx.take_along_axis(logits, t[:, None], axis=-1)[:, 0]
        nll += float((lse - tl).sum().item())
        g = mx.softmax(logits, axis=-1)
        g = g.at[mx.arange(g.shape[0]), t].add(-1.0)
        dh = dh.at[p].add((g.astype(mx.bfloat16) @ head).astype(mx.float32) * scale)
        ev(dh)
    return nll, dh


# ---------- the step ----------
def main():
    global SD
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--entries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="5914,5600", help="row lengths (cropped from the longest fitting entries)")
    ap.add_argument("--layers", default="36,37,38,39")
    ap.add_argument("--policy", choices=("bf16", "fp32"), default="bf16")
    ap.add_argument("--query-chunk", type=int, default=128)
    ap.add_argument("--cache-limit-gb", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--lowmem", type=int, default=1, help="token-chunked segment VJPs + per-row attention recompute")
    ap.add_argument("--vjp-chunk", type=int, default=1024)
    a = ap.parse_args()
    SD = mx.bfloat16 if a.policy == "bf16" else mx.float32
    mx.set_cache_limit(int(a.cache_limit_gb * 2**30))
    pack = Path(a.pack)
    env = benchlib.environment(TREE)
    env.update(gpu_users_start=benchlib.gpu_users(), load1_start=benchlib.load1(), policy=a.policy, lowmem=a.lowmem,
               vjp_chunk=a.vjp_chunk, swap_start=subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip(),
               MLX_METAL_GPU_ARCH=os.environ.get("MLX_METAL_GPU_ARCH"), arch_effective=mx.device_info().get("architecture"),
               rec_working_set_gb=mx.device_info().get("max_recommended_working_set_size", 0) / 1e9,
               memsize_gb=int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 1e9,
               wired_limit_mb=subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True).stdout.strip())
    exp_dec = stq.quant_from_config(str(pack / "config.json"), "expert_quant")
    trunk_dec = stq.quant_from_config(str(pack / "config.json"), "trunk_quant")
    layers = [int(x) for x in a.layers.split(",")]
    lengths = [int(x) for x in a.rows.split(",")]
    mark("start")
    entries = []
    for d in sorted(Path(a.entries).iterdir()):
        if (d / "entry.json").exists():
            entries.append((json.load(open(d / "entry.json"))["key"]["shape"][1], str(d / "state.safetensors")))
    entries.sort(reverse=True)
    rows = []
    used = set()
    for n in lengths:
        fit = [e for e in entries if e[0] >= n and e[1] not in used] or [e for e in entries if e[0] >= n]
        if not fit:
            raise SystemExit(f"no entry with >= {n} tokens")
        e = fit[-1]
        used.add(e[1])
        st = mx.load(e[1])
        rows.append({"len": n, "entry": Path(e[1]).parent.name[:12], "h": st["h"][0, :n].astype(SD),
                     "pre": st["pre"][0, :n].astype(mx.float32), "comp": mx.stop_gradient(st["kv0"][0, :n].astype(SD)),
                     "keys": st["kv1"][0, :n].astype(SD)})
    ev(*[r["h"] for r in rows])
    mark("entries_loaded")
    trunks = {L: Trunk(str(pack / f"model-trunk-{L}.safetensors"), trunk_dec, L) for L in layers}
    mark("trunks_decoded")
    head = head_dense(str(pack / "model-globals.safetensors"), trunk_dec)
    norm_w = bf16_tensor(str(pack / "model-globals.safetensors"), "norm.weight")
    ev(head)
    mark("head_resident")
    banks = {L: Banks(str(pack / f"model-layer-{L}.safetensors"), exp_dec, L) for L in layers}
    rng = np.random.default_rng(20261031)
    rank, scale = 16, 2.0
    adapters = {L: [mx.array(rng.standard_normal(sh).astype(np.float32) * 0.01)
                    for sh in ((rank, H_DIM), (Q_RANK, rank), (rank, O_GROUPS * O_RANK), (H_DIM, rank))] for L in layers}
    targets = [rng.integers(0, 129280, size=r["len"]) for r in rows]
    sup = [np.arange(r["len"]) >= int(r["len"] * 0.45) for r in rows]
    results = []
    for step in range(a.steps):
        for k in list(STATS):
            STATS[k] = 0 if k in ("evals", "bytes_read") else 0.0
        mx.reset_peak_memory()
        t_all = time.perf_counter()
        hs = [r["h"] for r in rows]
        pres = [r["pre"] for r in rows]
        comps = [r["comp"] for r in rows]
        # indexer once (layer 36; 37-39 reuse its selection)
        t0 = time.perf_counter()
        L0 = layers[0]
        sels = [indexer_select(hs[i], pres[i], adapters[L0][0], adapters[L0][1], trunks[L0], scale, rows[i]["keys"])
                for i in range(len(rows))]
        t_idx = time.perf_counter() - t0
        mark(f"s{step}_indexer")
        stores, inputs = {}, {}
        t0 = time.perf_counter()
        for L in layers:
            inputs[L] = (hs, pres)
            run = LayerRun(trunks[L], banks[L], comps, sels, scale, a.query_chunk)
            hs, pres, stores[L] = run.forward(hs, pres, adapters[L])
            mark(f"s{step}_fwd_L{L}")
        t_fwd = time.perf_counter() - t0
        t0 = time.perf_counter()
        d_out, d_pre, nll = [], [], 0.0
        for i in range(len(rows)):
            def collapse(h, p):
                return final_collapse(h, p, norm_w)
            hidden = collapse(hs[i], pres[i])
            n_sup = int(sup[i].sum())
            n_i, dh = ce_fwd_bwd(hidden, targets[i], sup[i], head, scale=1.0 / (n_sup * len(rows)))
            nll += n_i / n_sup / len(rows)  # D19: mean over rows of per-row per-token means
            _, (dh39, dp39) = mx.vjp(collapse, [hs[i], pres[i]], [dh.astype(hidden.dtype)])
            ev(dh39, dp39)
            d_out.append(dh39)
            d_pre.append(dp39)
        t_head = time.perf_counter() - t0
        mark(f"s{step}_head")
        t0 = time.perf_counter()
        grads = {}
        for L in reversed(layers):
            run = LayerRun(trunks[L], banks[L], comps, sels, scale, a.query_chunk)
            h_in, p_in = inputs[L]
            if a.lowmem:
                d_out, d_pre, grads[L] = run.backward_lowmem(h_in, p_in, adapters[L], stores[L], d_out, d_pre, a.vjp_chunk)
            else:
                d_out, d_pre, grads[L] = run.backward(h_in, p_in, adapters[L], stores[L], d_out, d_pre)
            del stores[L]
            mark(f"s{step}_bwd_L{L}")
        t_bwd = time.perf_counter() - t0
        total = time.perf_counter() - t_all
        nonfinite = int(sum(int((~mx.isfinite(g)).sum().item()) for L in layers for g in grads[L]))
        tokens = sum(r["len"] for r in rows)
        sup_tokens = int(sum(s.sum() for s in sup))
        results.append({"step": step, "rows": [(r["len"], r["entry"]) for r in rows], "tokens": tokens,
                        "supervised_tokens": sup_tokens, "t_indexer_s": t_idx, "t_fwd_s": t_fwd, "t_head_s": t_head,
                        "t_bwd_s": t_bwd, "t_step_s": total, "s_per_sequence": total / len(rows),
                        "s_per_1k_processed": total / tokens * 1e3, "s_per_1k_supervised": total / sup_tokens * 1e3,
                        "loss_d19": nll, "nonfinite_grads": nonfinite,
                        "peak_gb": mx.get_peak_memory() / 1e9, "stats": dict(STATS),
                        "grad_norms": {L: [float(mx.linalg.norm(g).item()) for g in grads[L]] for L in layers}})
        print(json.dumps({k: results[-1][k] for k in ("step", "t_step_s", "t_fwd_s", "t_head_s", "t_bwd_s",
                                                      "peak_gb", "nonfinite_grads")}), flush=True)
        benchlib.write(Path(a.out), env, {"steps": results, "memory": MEM})
    print(benchlib.write(Path(a.out), env, {"steps": results, "memory": MEM}))


if __name__ == "__main__":
    main()
