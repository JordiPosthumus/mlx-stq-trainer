"""P1.2 throughput spike (PLAN v2 §3/§11): one real-shaped DeepSeek-V4.1 layer 36 trained under the chosen schedule.

What it is: a COST-faithful layer (shapes, FLOPs, memory traffic, decode, I/O, evals), not a numerics-faithful one —
P1.3+ ports the exact semantics. Real STQ weights from the pack (trunk + routed banks of layer 36), real gate/norm/hc
tensors; synthetic boundary states with injected massive-activation channels; routing sampled from the pack's
expert_usage.json for layer 36 (realistic load balance) while the gate GEMM still runs for its cost.

Schedule (layer-major over the step's R rows):
- trunk projections decoded ONCE per job (frozen; ~0.33 GB fp16 per layer resident);
- routed experts: banks streamed from the pack file once per pass; each expert decoded once per pass and applied to
  every row's tokens with a SEPARATE GEMM per row (per-row numerics independent of batch composition);
- pass 1 = forward (stores per-row layer input + the MoE output + the taped routing/selection);
- pass 2 = recompute + backward via mx.vjp over the layer; the MoE replays its stored output in the recompute and
  re-decodes once in its VJP (2 decodes per step per layer); the sparse core recomputes one query chunk at a time in
  its VJP; the indexer runs once (forward-only, taped).
Measures per (S, R): pass-1 / pass-2 seconds, decode seconds, routed GEMM seconds, attention+indexer seconds, bytes
read from storage, peak memory, evals issued by this code, non-finite counts.

  python bench/spike_layer.py --pack <dir> --out bench/out/<host>-spike.json [--lengths 2048,4096,6144] [--rows 1,2]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench")); sys.path.insert(0, str(TREE / "bench" / "quarantine"))
import benchlib  # noqa: E402
from exl3_mlx import stq  # noqa: E402
from exl3_mlx.stq_linear import stq_base  # noqa: E402

LAYER = 36
H_DIM, HC, HEADS, HEAD_D, ROPE_D = 5120, 4, 64, 512, 64
Q_RANK, O_GROUPS, O_RANK = 1280, 8, 1024
IDX_HEADS, IDX_D, IDX_TOPK, WINDOW = 32, 128, 512, 128
N_EXP, TOPK, INTER = 384, 6, 2304
STATS = {"evals": 0, "bytes_read": 0, "t_decode": 0.0, "t_routed": 0.0, "t_read": 0.0}


def ev(*xs):
    STATS["evals"] += 1
    mx.eval(*xs)


def rms_norm(x, w, eps=1e-20):
    return x * mx.rsqrt((x * x).mean(axis=-1, keepdims=True) + eps) * w


def bf16_tensor(path, name):
    a = stq.st_read(path, name)
    _, h = stq.st_header(path)
    t = h[name]
    if t["dtype"] == "BF16":
        a = (a.astype(np.uint32) << 16).view(np.float32)
    return mx.array(a.reshape(t["shape"]).astype(np.float32))


class Trunk:
    """Layer-36 trunk: STQ projections decoded once (fp16, resident), fp32 small tensors."""

    def __init__(self, tshard, dec):
        def lin(base, bank=0):
            tr, su, sv = stq.read_stq_linear(tshard, f"layers.{LAYER}.{base}", bank)
            STATS["bytes_read"] += tr.nbytes + su.nbytes + sv.nbytes
            m = stq.decode(mx.array(tr), dec)
            return (m, mx.array(su.astype(np.float32)), mx.array(sv.astype(np.float32)))
        t0 = time.perf_counter()
        self.wq_a, self.wq_b, self.wkv = lin("attn.wq_a"), lin("attn.wq_b"), lin("attn.wkv")
        self.wo_a = [lin("attn.wo_a", g) for g in range(O_GROUPS)]
        self.wo_b, self.iq_b = lin("attn.wo_b"), lin("attn.indexer.wq_b")
        self.w1, self.w3, self.w2 = (lin(f"ffn.shared_experts.{w}") for w in ("w1", "w3", "w2"))
        get = lambda n: bf16_tensor(tshard, f"layers.{LAYER}.{n}")
        self.gate_w, self.gate_b = get("ffn.gate.weight"), get("ffn.gate.bias")
        self.idx_w = get("attn.indexer.weights_proj.weight")
        self.q_norm, self.kv_norm = get("attn.q_norm.weight"), get("attn.kv_norm.weight")
        self.attn_norm, self.ffn_norm = get("attn_norm.weight"), get("ffn_norm.weight")
        self.sink = get("attn.attn_sink")
        self.hc = {k: get(f"hc_{k}") for k in ("attn_fn", "attn_base", "attn_scale", "ffn_fn", "ffn_base",
                                               "ffn_scale")}
        ev(*[a for t in (self.wq_a, self.wq_b, self.wkv, self.wo_b, self.iq_b, self.w1, self.w3, self.w2)
             for a in t], *[a for t in self.wo_a for a in t])
        self.t_decode_once = time.perf_counter() - t0


def lin(x, t):
    return stq_base(x, t[0], t[1], t[2])


def lora(x, ab, scale):
    a, b = ab
    return (x @ a.T) @ b.T * scale


def sinkhorn(logits, iters=20, eps=1e-6):
    p = mx.softmax(logits, axis=-1) + eps
    for _ in range(iters):
        p = p / p.sum(axis=-1, keepdims=True)
        p = p / p.sum(axis=-2, keepdims=True)
    return p


def hc_split(h, fn, base, scale):
    s = h.shape[0]
    flat = h.reshape(s, HC * H_DIM)
    mix = (rms_norm(flat, 1.0) @ fn.T) * scale[0] + base
    pre = mx.sigmoid(mix[:, :HC])
    post = 2 * mx.sigmoid(mix[:, HC:2 * HC])
    comb = sinkhorn(mix[:, 2 * HC:].reshape(s, HC, HC))
    return pre, post, comb


def hc_post(value, h, post, comb):
    return post[..., None] * value[:, None, :] + mx.einsum("sij,sjd->sid", comb, h)


def rope(x, pos):
    d = ROPE_D
    f = 1.0 / (160000.0 ** (mx.arange(0, d, 2, dtype=mx.float32) / d))
    ang = pos[:, None].astype(mx.float32) * f[None]
    c, s_ = mx.cos(ang), mx.sin(ang)
    lead = x[..., :-d]
    r = x[..., -d:].reshape(*x.shape[:-1], d // 2, 2)
    a, b = r[..., 0], r[..., 1]
    shape = (x.shape[0],) + (1,) * (x.ndim - 2) + (d // 2,)
    c, s_ = c.reshape(shape), s_.reshape(shape)
    rot = mx.stack([a * c - b * s_, a * s_ + b * c], axis=-1).reshape(*x.shape[:-1], d)
    return mx.concatenate([lead, rot], axis=-1)


# ---------- sparse core: custom VJP, one query chunk at a time ----------
def _core_chunk(q, kv_win, comp, sel, sink, q0):
    qc = q.shape[0]
    pos = mx.arange(q0, q0 + qc)
    widx = pos[:, None] - mx.arange(WINDOW - 1, -1, -1)[None]  # last WINDOW positions incl. self
    wvalid = widx >= 0
    keys = mx.concatenate([mx.take(kv_win, mx.maximum(widx, 0), axis=0),
                           mx.take(comp, mx.maximum(sel, 0), axis=0)], axis=1)  # [qc, W+K, D]
    valid = mx.concatenate([wvalid, sel >= 0], axis=1)
    sc = (q @ keys.transpose(0, 2, 1)) / math.sqrt(HEAD_D)  # [qc, H, W+K]
    sc = mx.where(valid[:, None, :], sc, -mx.inf)
    m = mx.maximum(sc.max(axis=-1, keepdims=True), sink[None, :, None])
    e = mx.exp(sc - m)
    den = e.sum(axis=-1, keepdims=True) + mx.exp(sink[None, :, None] - m)
    return (e / den) @ keys, widx, wvalid


def sparse_core(q, kv_win, comp, sel, sink, chunk):
    s = q.shape[0]

    @mx.custom_function
    def f(q_, kv_):
        outs = [_core_chunk(q_[i:i + chunk], kv_, comp, sel[i:i + chunk], sink, i)[0] for i in range(0, s, chunk)]
        return mx.concatenate(outs, axis=0)

    @f.vjp
    def f_vjp(primals, cot, out):
        q_, kv_ = primals
        dq_parts, dkv = [], mx.zeros(kv_.shape, dtype=kv_.dtype)
        for i in range(0, s, chunk):
            def g(qq, kk):
                return _core_chunk(qq, kk, comp, sel[i:i + chunk], sink, i)[0]
            _, (dqq, dkk) = mx.vjp(g, [q_[i:i + chunk], kv_], [cot[i:i + chunk]])
            dkv = dkv + dkk
            dq_parts.append(dqq)
            ev(dq_parts[-1], dkv)
        return mx.concatenate(dq_parts, axis=0), dkv

    return f(q, kv_win)


# ---------- indexer (forward only, taped) ----------
def indexer_select(qr, x, keys, tr, chunk=256):
    qi = lin(qr, tr.iq_b).reshape(-1, IDX_HEADS, IDX_D)
    w = x @ tr.idx_w.T  # [S, 32]
    s = qr.shape[0]
    sels = []
    for i in range(0, s, chunk):
        q = qi[i:i + chunk]
        sc = (q.reshape(-1, IDX_D) @ keys.T).reshape(q.shape[0], IDX_HEADS, s)
        sc = (mx.maximum(sc, 0) * w[i:i + chunk, :, None]).sum(axis=1)  # [qc, S]
        pos = mx.arange(i, i + q.shape[0])
        sc = mx.where(mx.arange(s)[None] <= pos[:, None], sc, -mx.inf)
        k = min(IDX_TOPK, s)
        top = mx.argpartition(-sc, kth=k - 1, axis=-1)[:, :k]
        ok = mx.take_along_axis(sc, top, axis=-1) > -mx.inf
        sels.append(mx.where(ok, top.astype(mx.int32), mx.array(-1, dtype=mx.int32)))
        ev(sels[-1])
    return mx.concatenate(sels, axis=0)


# ---------- routed experts: layer-major, decode once per pass, per-row GEMMs ----------
class RoutedBanks:
    def __init__(self, lshard, dec):
        self.path, self.dec = lshard, dec
        self.sizes = stq.layer_group_sizes(lshard, LAYER)

    def read(self, expert):
        g, b = stq.expert_bank(self.sizes, expert)
        t0 = time.perf_counter()
        out = []
        for proj in ("gate_proj", "up_proj", "down_proj"):
            tr, su, sv = stq.read_stq_linear(self.path, f"model.layers.{LAYER}.mlp.switch_mlp.{proj}.g{g}", b)
            STATS["bytes_read"] += tr.nbytes + su.nbytes + sv.nbytes
            out.append((tr, su, sv))
        STATS["t_read"] += time.perf_counter() - t0
        return out

    def decoded(self, expert):
        raw = self.read(expert)
        t0 = time.perf_counter()
        ms = [(stq.decode(mx.array(tr), self.dec), mx.array(su.astype(np.float32)), mx.array(sv.astype(np.float32)))
              for tr, su, sv in raw]
        ev(*[m[0] for m in ms])
        STATS["t_decode"] += time.perf_counter() - t0
        return ms


def expert_ffn(x, ms, limit=10.0):
    g, u = lin(x, ms[0]), lin(x, ms[1])
    g = mx.minimum(g, limit)
    u = mx.clip(u, -limit, limit)
    return lin((g * mx.sigmoid(g)) * u, ms[2])


def make_moe(banks, plans, stored, chunk_experts):
    """plans[r] = (expert ids [T*6], token ids [T*6], weights [T*6]) per row; stored: dict for the replayed outputs."""
    nrows = len(plans)

    def per_expert_tokens(r):
        e, t, w = plans[r]
        order = np.argsort(e, kind="stable")
        e, t, w = e[order], t[order], w[order]
        bounds = np.searchsorted(e, np.arange(N_EXP + 1))
        return [(t[bounds[k]:bounds[k + 1]], w[bounds[k]:bounds[k + 1]]) for k in range(N_EXP)]

    groups = [per_expert_tokens(r) for r in range(nrows)]

    def forward(xs):
        outs = [mx.zeros(x.shape, dtype=mx.float32) for x in xs]
        for k in range(N_EXP):
            if not any(len(groups[r][k][0]) for r in range(nrows)):
                continue
            ms = banks.decoded(k)
            t0 = time.perf_counter()
            for r in range(nrows):
                tok, w = groups[r][k]
                if len(tok) == 0:
                    continue
                ti = mx.array(tok.astype(np.int32))
                y = expert_ffn(mx.take(xs[r], ti, axis=0), ms) * mx.array(w.astype(np.float32))[:, None]
                outs[r] = outs[r].at[ti].add(y)
            if k % chunk_experts == chunk_experts - 1:
                ev(*outs)
            STATS["t_routed"] += time.perf_counter() - t0
        ev(*outs)
        return outs

    @mx.custom_function
    def moe(*xs):
        if "out" in stored:  # recompute: replay pass 1's output (identical inputs; P1.6 checks determinism)
            return tuple(stored["out"])
        out = forward(list(xs))
        stored["out"] = out
        return tuple(out)

    @moe.vjp
    def moe_vjp(primals, cots, outs):
        # MLX passes a lone positional primal as the array itself, several as a tuple
        primals = tuple(primals) if isinstance(primals, (tuple, list)) else (primals,)
        cots = tuple(cots) if isinstance(cots, (tuple, list)) else (cots,)
        dxs = [mx.zeros(p.shape, dtype=mx.float32) for p in primals]
        for k in range(N_EXP):
            if not any(len(groups[r][k][0]) for r in range(nrows)):
                continue
            ms = banks.decoded(k)
            t0 = time.perf_counter()
            for r in range(nrows):
                tok, w = groups[r][k]
                if len(tok) == 0:
                    continue
                ti = mx.array(tok.astype(np.int32))
                xw = mx.take(primals[r], ti, axis=0)
                cw = mx.take(cots[r], ti, axis=0) * mx.array(w.astype(np.float32))[:, None]
                _, (dx,) = mx.vjp(lambda z: expert_ffn(z, ms), [xw], [cw])
                dxs[r] = dxs[r].at[ti].add(dx)
            if k % chunk_experts == chunk_experts - 1:
                ev(*dxs)
            STATS["t_routed"] += time.perf_counter() - t0
        ev(*dxs)
        return tuple(dxs)

    return moe


def sample_routing(usage, s, rng):
    p = np.asarray(usage, np.float64)
    p = p / p.sum()
    e = np.stack([rng.choice(N_EXP, size=TOPK, replace=False, p=p) for _ in range(s)])  # [S, 6]
    w = rng.random((s, TOPK)).astype(np.float32)
    w = 1.5 * w / w.sum(axis=1, keepdims=True)
    t = np.repeat(np.arange(s), TOPK)
    return e.reshape(-1), t, w.reshape(-1)


# ---------- one layer ----------
def layer_forward(hs, pres, tr, ad, scale, comps, keys_l, sels, moe, chunk):
    """hs[r] [S,4,5120] fp32 -> new hs (list); attention per row, MoE across rows (moe = layer-major function)."""
    attn_vals, ffn_in, mids, posts = [], [], [], []
    for r, h in enumerate(hs):
        s = h.shape[0]
        pre, post, comb = hc_split(h, tr.hc["attn_fn"], tr.hc["attn_base"], tr.hc["attn_scale"])
        x = rms_norm((pre[..., None] * h).sum(axis=1), tr.attn_norm)
        qa = lin(x, tr.wq_a) + lora(x, ad["wq_a"], scale)
        qr = rms_norm(qa, tr.q_norm)
        pos = mx.arange(s)
        q = rope(lin(qr, tr.wq_b).reshape(s, HEADS, HEAD_D), pos)
        kv = rope(rms_norm(lin(x, tr.wkv), tr.kv_norm), pos)
        o = sparse_core(q, kv, comps[r], sels[r], tr.sink, chunk)  # [S, H, D]
        o = rope(o, -pos).reshape(s, O_GROUPS, (HEADS // O_GROUPS) * HEAD_D)
        oa = mx.concatenate([lin(o[:, g], tr.wo_a[g]) for g in range(O_GROUPS)], axis=-1)
        val = lin(oa, tr.wo_b) + lora(oa, ad["wo_b"], scale)
        h = hc_post(val, h, post, comb)
        pre2, post2, comb2 = hc_split(h, tr.hc["ffn_fn"], tr.hc["ffn_base"], tr.hc["ffn_scale"])
        xf = rms_norm((pre2[..., None] * h).sum(axis=1), tr.ffn_norm)
        _ = xf @ tr.gate_w.T + tr.gate_b  # gate GEMM for its cost (routing is taped)
        mids.append((h, post2, comb2))
        ffn_in.append(xf)
    routed = moe(*ffn_in)
    out = []
    for r, (h, post2, comb2) in enumerate(mids):
        xf = ffn_in[r]
        g1 = mx.minimum(lin(xf, tr.w1), 10.0)
        shared = lin(g1 * mx.sigmoid(g1) * mx.clip(lin(xf, tr.w3), -10.0, 10.0), tr.w2)
        out.append(hc_post(routed[r] + shared, h, post2, comb2))
    return out


def synthetic_states(s, rng):
    h = rng.standard_normal((s, HC, H_DIM)).astype(np.float32)
    h[:, :, [17, 911, 2048]] *= 3.0e3  # massive-activation channels (DeepSeek-style), beyond fp16's range after mix
    comp = rng.standard_normal((s, HEAD_D)).astype(np.float32)
    keys = rng.standard_normal((s, IDX_D)).astype(np.float32)
    return mx.array(h), mx.array(comp), mx.array(keys)


def run_case(tr, banks, usage, s, nrows, chunk, chunk_experts, rng):
    for k in ("evals", "bytes_read", "t_decode", "t_routed", "t_read"):
        STATS[k] = 0 if k in ("evals", "bytes_read") else 0.0
    rank, scale = 16, 2.0
    ad = {"wq_a": (mx.array(rng.standard_normal((rank, H_DIM)).astype(np.float32) * 0.01),
                   mx.array(rng.standard_normal((Q_RANK, rank)).astype(np.float32) * 0.01)),
          "wo_b": (mx.array(rng.standard_normal((rank, O_GROUPS * O_RANK)).astype(np.float32) * 0.01),
                   mx.array(rng.standard_normal((H_DIM, rank)).astype(np.float32) * 0.01))}
    states = [synthetic_states(s, rng) for _ in range(nrows)]
    hs = [st[0] for st in states]
    comps = [mx.stop_gradient(st[1]) for st in states]
    plans = [sample_routing(usage, s, rng) for _ in range(nrows)]
    mx.reset_peak_memory()
    # indexer (forward only, once per step; its selection is taped and replayed)
    t0 = time.perf_counter()
    sels = []
    for r in range(nrows):
        pre, _, _ = hc_split(hs[r], tr.hc["attn_fn"], tr.hc["attn_base"], tr.hc["attn_scale"])
        x = rms_norm((pre[..., None] * hs[r]).sum(axis=1), tr.attn_norm)
        qr = rms_norm(lin(x, tr.wq_a) + lora(x, ad["wq_a"], scale), tr.q_norm)
        sels.append(indexer_select(qr, x, states[r][2], tr))
    t_idx = time.perf_counter() - t0
    stored = {}
    moe = make_moe(banks, plans, stored, chunk_experts)
    # pass 1: forward
    t0 = time.perf_counter()
    outs = layer_forward(hs, None, tr, ad, scale, comps, None, sels, moe, chunk)
    ev(*outs)
    t1 = time.perf_counter() - t0
    p1 = dict(STATS)
    # pass 2: recompute + backward (cotangent stands in for the next layer's gradient)
    cots = [mx.array(rng.standard_normal(o.shape).astype(np.float32) * 1e-6) for o in outs]

    def f(*args):
        hs_ = list(args[:nrows])
        adl = {"wq_a": (args[nrows], args[nrows + 1]), "wo_b": (args[nrows + 2], args[nrows + 3])}
        return layer_forward(hs_, None, tr, adl, scale, comps, None, sels, moe, chunk)

    t0 = time.perf_counter()
    prim = hs + [ad["wq_a"][0], ad["wq_a"][1], ad["wo_b"][0], ad["wo_b"][1]]
    _, grads = mx.vjp(f, prim, cots)
    ev(*grads)
    t2 = time.perf_counter() - t0
    nonfinite = int(sum(int((~mx.isfinite(g)).sum().item()) for g in grads))
    toks = s * nrows
    return {"S": s, "rows": nrows, "tokens": toks, "query_chunk": chunk, "expert_chunk": chunk_experts,
            "t_indexer_s": t_idx, "t_pass1_fwd_s": t1, "t_pass2_recompute_bwd_s": t2,
            "t_layer_total_s": t_idx + t1 + t2,
            "pass1": {k: p1[k] for k in ("t_decode", "t_routed", "t_read", "bytes_read", "evals")},
            "pass2": {k: STATS[k] - p1[k] for k in ("t_decode", "t_routed", "t_read", "bytes_read", "evals")},
            "peak_memory_gb": mx.get_peak_memory() / 1e9, "nonfinite_grads": nonfinite,
            "grad_norm_lora": [float(mx.linalg.norm(g).item()) for g in grads[nrows:]],
            "s_per_1k_tokens": (t_idx + t1 + t2) / toks * 1e3, "load1_after": benchlib.load1()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="2048,4096,6144")
    ap.add_argument("--rows", default="1,2")
    ap.add_argument("--query-chunk", type=int, default=128)
    ap.add_argument("--expert-chunk", type=int, default=16)
    ap.add_argument("--cache-limit-gb", type=float, default=4.0)
    a = ap.parse_args()
    pack = Path(a.pack)
    mx.set_cache_limit(int(a.cache_limit_gb * 2**30))
    env = benchlib.environment(TREE)
    env["gpu_users_start"] = benchlib.gpu_users()
    env["load1_start"] = benchlib.load1()
    env["pack"] = str(pack)
    exp_dec = stq.quant_from_config(str(pack / "config.json"), "expert_quant")
    trunk_dec = stq.quant_from_config(str(pack / "config.json"), "trunk_quant")
    usage = json.load(open(pack / "expert_usage.json"))["layers"][LAYER]
    tr = Trunk(str(pack / f"model-trunk-{LAYER}.safetensors"), trunk_dec)
    banks = RoutedBanks(str(pack / f"model-layer-{LAYER}.safetensors"), exp_dec)
    res = {"trunk_decode_once_s": tr.t_decode_once, "cases": []}
    rng = np.random.default_rng(20261031)
    for s in [int(x) for x in a.lengths.split(",")]:
        for r in [int(x) for x in a.rows.split(",")]:
            case = run_case(tr, banks, usage, s, r, a.query_chunk, a.expert_chunk, rng)
            res["cases"].append(case)
            print(json.dumps({k: case[k] for k in ("S", "rows", "t_indexer_s", "t_pass1_fwd_s",
                                                   "t_pass2_recompute_bwd_s", "peak_memory_gb",
                                                   "load1_after")}), flush=True)
            benchlib.write(Path(a.out), env, res)
    print(benchlib.write(Path(a.out), env, res))


if __name__ == "__main__":
    main()
