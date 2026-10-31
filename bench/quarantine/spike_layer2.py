"""P1.2 throughput spike v2: the backward is an explicit chain of segment VJPs called OUTSIDE any MLX transform, so
per-chunk mx.eval really bounds memory. (v1's custom VJPs under mx.vjp kept every expert's working set alive: the probe
on the M5 Pro showed eval-inside-VJP does not bound memory, 82.5 GB peak at S=256.)

Per layer, R rows, layer-major:
  pass 1 (forward, no tape): per row  attn segments -> xf;  MoE across rows (each expert decoded once, per-row GEMMs,
          eval per expert chunk);  per row  ffn_post -> out.  Indexer once per row (taped selection).
  pass 2 (recompute + backward), per row: recompute attn_pre -> (q, kv), core -> o, attn_post -> h_attn, ffn_pre -> xf
          (stored activations ~2.3 GB/row at 6k); vjp(ffn_post) -> d_routed, d_xf_shared, ...;
          MoE backward across rows (decode once per expert, per-row vjp per expert, eval per chunk);
          per row: vjp(ffn_pre), vjp(attn_post), manual chunked core backward, vjp(attn_pre) -> d_h_in, LoRA grads.
  => 2 routed decodes per layer per step (pass 1, MoE backward); the MoE forward is not recomputed.
Cost-faithful, not numerics-faithful (P1.3+). Results are written by the script (benchlib) with load/thermal/GPU users.

  python bench/spike_layer2.py --pack <dir> --out <json> [--lengths 2048,4096,6144] [--rows 1,2]
Tier A precision on M5-family GPUs needs MLX_METAL_GPU_ARCH=applegpu_g16s (non-NAX kernels; the env is recorded).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench")); sys.path.insert(0, str(TREE / "bench" / "quarantine"))
import benchlib  # noqa: E402
import spike_layer as S1  # noqa: E402  (helpers: Trunk, lin, lora, rms_norm, hc_split, hc_post, rope, ...)
from exl3_mlx import stq  # noqa: E402

ev, STATS = S1.ev, S1.STATS
H_DIM, HEADS, HEAD_D, O_GROUPS = S1.H_DIM, S1.HEADS, S1.HEAD_D, S1.O_GROUPS
N_EXP = S1.N_EXP


# ---------- segments (pure functions of arrays; LoRA params passed explicitly) ----------
def attn_pre(h, a_q, b_q, tr, scale):
    s = h.shape[0]
    pre, post, comb = S1.hc_split(h, tr.hc["attn_fn"], tr.hc["attn_base"], tr.hc["attn_scale"])
    x = S1.rms_norm((pre[..., None] * h).sum(axis=1), tr.attn_norm)
    qa = S1.lin(x, tr.wq_a) + S1.lora(x, (a_q, b_q), scale)
    qr = S1.rms_norm(qa, tr.q_norm)
    pos = mx.arange(s)
    q = S1.rope(S1.lin(qr, tr.wq_b).reshape(s, HEADS, HEAD_D), pos)
    kv = S1.rope(S1.rms_norm(S1.lin(x, tr.wkv), tr.kv_norm), pos)
    return q, kv, post, comb


def attn_post(o, h, post, comb, a_o, b_o, tr, scale):
    s = o.shape[0]
    o = S1.rope(o, -mx.arange(s)).reshape(s, O_GROUPS, (HEADS // O_GROUPS) * HEAD_D)
    oa = mx.concatenate([S1.lin(o[:, g], tr.wo_a[g]) for g in range(O_GROUPS)], axis=-1)
    val = S1.lin(oa, tr.wo_b) + S1.lora(oa, (a_o, b_o), scale)
    return S1.hc_post(val, h, post, comb)


def ffn_pre(h_attn, tr):
    pre2, post2, comb2 = S1.hc_split(h_attn, tr.hc["ffn_fn"], tr.hc["ffn_base"], tr.hc["ffn_scale"])
    xf = S1.rms_norm((pre2[..., None] * h_attn).sum(axis=1), tr.ffn_norm)
    _ = xf @ tr.gate_w.T + tr.gate_b  # gate GEMM for its cost (routing is taped); not returned
    return xf, post2, comb2, _


def ffn_post(xf, routed, h_attn, post2, comb2, tr):
    g1 = mx.minimum(S1.lin(xf, tr.w1), 10.0)
    shared = S1.lin(g1 * mx.sigmoid(g1) * mx.clip(S1.lin(xf, tr.w3), -10.0, 10.0), tr.w2)
    return S1.hc_post(routed + shared, h_attn, post2, comb2)


# ---------- sparse core: manual chunked forward/backward (no outer transform) ----------
def core_fwd(q, kv, comp, sel, sink, chunk):
    outs = []
    for i in range(0, q.shape[0], chunk):
        outs.append(S1._core_chunk(q[i:i + chunk], kv, comp, sel[i:i + chunk], sink, i)[0])
        ev(outs[-1])
    return mx.concatenate(outs, axis=0)


def core_bwd(q, kv, comp, sel, sink, cot, chunk):
    dq, dkv = [], mx.zeros(kv.shape, dtype=mx.float32)
    for i in range(0, q.shape[0], chunk):
        def g(qq, kk, i=i):
            return S1._core_chunk(qq, kk, comp, sel[i:i + chunk], sink, i)[0]
        _, (dqq, dkk) = mx.vjp(g, [q[i:i + chunk], kv], [cot[i:i + chunk]])
        dkv = dkv + dkk
        dq.append(dqq)
        ev(dq[-1], dkv)
    return mx.concatenate(dq, axis=0), dkv


# ---------- routed MoE: manual layer-major forward/backward ----------
def moe_groups(plans):
    out = []
    for e, t, w in plans:
        order = np.argsort(e, kind="stable")
        e, t, w = e[order], t[order], w[order]
        b = np.searchsorted(e, np.arange(N_EXP + 1))
        out.append([(t[b[k]:b[k + 1]], w[b[k]:b[k + 1]]) for k in range(N_EXP)])
    return out


def moe_fwd(banks, groups, xs, chunk_experts):
    outs = [mx.zeros(x.shape, dtype=mx.float32) for x in xs]
    for k in range(N_EXP):
        if not any(len(g[k][0]) for g in groups):
            continue
        ms = banks.decoded(k)
        t0 = time.perf_counter()
        for r, g in enumerate(groups):
            tok, w = g[k]
            if len(tok):
                ti = mx.array(tok.astype(np.int32))
                y = S1.expert_ffn(mx.take(xs[r], ti, axis=0), ms) * mx.array(w.astype(np.float32))[:, None]
                outs[r] = outs[r].at[ti].add(y)
        if k % chunk_experts == chunk_experts - 1:
            ev(*outs)
        STATS["t_routed"] += time.perf_counter() - t0
    ev(*outs)
    return outs


def moe_bwd(banks, groups, xs, cots, chunk_experts):
    dxs = [mx.zeros(x.shape, dtype=mx.float32) for x in xs]
    for k in range(N_EXP):
        if not any(len(g[k][0]) for g in groups):
            continue
        ms = banks.decoded(k)
        t0 = time.perf_counter()
        for r, g in enumerate(groups):
            tok, w = g[k]
            if len(tok):
                ti = mx.array(tok.astype(np.int32))
                cw = mx.take(cots[r], ti, axis=0) * mx.array(w.astype(np.float32))[:, None]
                _, (dx,) = mx.vjp(lambda z: S1.expert_ffn(z, ms), [mx.take(xs[r], ti, axis=0)], [cw])
                dxs[r] = dxs[r].at[ti].add(dx)
        if k % chunk_experts == chunk_experts - 1:
            ev(*dxs)
        STATS["t_routed"] += time.perf_counter() - t0
    ev(*dxs)
    return dxs


ENTRIES = []  # [(length, state.safetensors path)] sorted by length; filled by --entries


def load_entries(root):
    out = []
    for d in sorted(Path(root).iterdir()):
        if (d / "entry.json").exists() and (d / "state.safetensors").exists():
            out.append((json.load(open(d / "entry.json"))["key"]["shape"][1], str(d / "state.safetensors")))
    return sorted(out, reverse=True)


# ---------- one layer, one step ----------
def run_case(tr, banks, usage, s, nrows, chunk, chunk_experts, rng):
    for k in list(STATS):
        STATS[k] = 0 if k in ("evals", "bytes_read") else 0.0
    rank, scale = 16, 2.0
    ad = [mx.array(rng.standard_normal(sh).astype(np.float32) * 0.01)
          for sh in ((rank, H_DIM), (S1.Q_RANK, rank), (rank, O_GROUPS * S1.O_RANK), (H_DIM, rank))]
    if ENTRIES:
        fit = [e for e in ENTRIES if e[0] >= s]
        if not fit:
            raise SystemExit(f"no real entry with >= {s} tokens")
        states = []
        for r in range(nrows):
            st = mx.load(fit[r % len(fit)][1])  # real 3090 group-1 boundary state, cropped (causal, so valid)
            states.append((st["h"][0, :s].astype(mx.float32), mx.stop_gradient(st["kv0"][0, :s].astype(mx.float32)),
                           st["kv1"][0, :s].astype(mx.float32)))
    else:
        states = [S1.synthetic_states(s, rng) for _ in range(nrows)]
    hs, comps, keys = [st[0] for st in states], [st[1] for st in states], [st[2] for st in states]
    h_absmax = max(float(mx.abs(h).max().item()) for h in hs)
    groups = moe_groups([S1.sample_routing(usage, s, rng) for _ in range(nrows)])
    mx.reset_peak_memory()
    t = {}

    # indexer once per row (taped)
    t0 = time.perf_counter()
    sels = []
    for r in range(nrows):
        pre, _, _ = S1.hc_split(hs[r], tr.hc["attn_fn"], tr.hc["attn_base"], tr.hc["attn_scale"])
        x = S1.rms_norm((pre[..., None] * hs[r]).sum(axis=1), tr.attn_norm)
        qr = S1.rms_norm(S1.lin(x, tr.wq_a) + S1.lora(x, (ad[0], ad[1]), scale), tr.q_norm)
        sels.append(S1.indexer_select(qr, x, keys[r], tr))
    t["indexer"] = time.perf_counter() - t0

    # pass 1: forward
    t0 = time.perf_counter()
    xfs, mids = [], []
    for r in range(nrows):
        q, kv, post, comb = attn_pre(hs[r], ad[0], ad[1], tr, scale)
        ev(q, kv)
        o = core_fwd(q, kv, comps[r], sels[r], tr.sink, chunk)
        h_attn = attn_post(o, hs[r], post, comb, ad[2], ad[3], tr, scale)
        xf, post2, comb2, gl = ffn_pre(h_attn, tr)
        ev(h_attn, xf, gl)
        xfs.append(xf)
        mids.append((h_attn, post2, comb2))
    routed = moe_fwd(banks, groups, xfs, chunk_experts)
    outs = []
    for r in range(nrows):
        outs.append(ffn_post(xfs[r], routed[r], *mids[r], tr))
        ev(outs[-1])
    t["pass1"] = time.perf_counter() - t0
    p1 = dict(STATS)
    del xfs, mids, routed

    # pass 2: recompute + backward
    t0 = time.perf_counter()
    cots = [mx.array(rng.standard_normal(o.shape).astype(np.float32) * 1e-6) for o in outs]
    rec, d_routed, partial = [], [], []
    for r in range(nrows):  # recompute activations, then the ffn_post VJP
        q, kv, post, comb = attn_pre(hs[r], ad[0], ad[1], tr, scale)
        ev(q, kv)
        o = core_fwd(q, kv, comps[r], sels[r], tr.sink, chunk)
        h_attn = attn_post(o, hs[r], post, comb, ad[2], ad[3], tr, scale)
        xf, post2, comb2, _ = ffn_pre(h_attn, tr)
        ev(h_attn, xf, post2, comb2)
        rec.append((q, kv, post, comb, o, h_attn, xf, post2, comb2))
    # MoE input cotangent needs routed output only through ffn_post's linear sum: d_routed = d(sum) — get it via vjp
    routed_zero = [mx.zeros(rec[r][6].shape, dtype=mx.float32) for r in range(nrows)]
    for r in range(nrows):
        q, kv, post, comb, o, h_attn, xf, post2, comb2 = rec[r]
        _, (dxf_s, dro, dha1, dp2, dc2) = mx.vjp(lambda a, b, c, d, e: ffn_post(a, b, c, d, e, tr),
                                                 [xf, routed_zero[r], h_attn, post2, comb2], [cots[r]])
        ev(dxf_s, dro, dha1, dp2, dc2)
        d_routed.append(dro)
        partial.append((dxf_s, dha1, dp2, dc2))
    dxf_moe = moe_bwd(banks, groups, [rec[r][6] for r in range(nrows)], d_routed, chunk_experts)
    grads = [mx.zeros(a.shape) for a in ad]
    dh_in = []
    for r in range(nrows):
        q, kv, post, comb, o, h_attn, xf, post2, comb2 = rec[r]
        dxf_s, dha1, dp2, dc2 = partial[r]
        _, (dha2,) = mx.vjp(lambda ha: tuple(ffn_pre(ha, tr)[:3]), [h_attn], [dxf_s + dxf_moe[r], dp2, dc2])
        dha = dha1 + dha2
        ev(dha)
        _, (do, dh1, dpost, dcomb, dao, dbo) = mx.vjp(
            lambda oo, hh, pp, cc, aa, bb: attn_post(oo, hh, pp, cc, aa, bb, tr, scale),
            [o, hs[r], post, comb, ad[2], ad[3]], [dha])
        ev(do, dh1, dpost, dcomb, dao, dbo)
        dq, dkv = core_bwd(q, kv, comps[r], sels[r], tr.sink, do, chunk)
        _, (dh0, daq, dbq) = mx.vjp(lambda hh, aa, bb: attn_pre(hh, aa, bb, tr, scale),
                                    [hs[r], ad[0], ad[1]], [dq, dkv, dpost, dcomb])
        ev(dh0, daq, dbq)
        dh_in.append(dh0 + dh1)
        grads = [grads[0] + daq, grads[1] + dbq, grads[2] + dao, grads[3] + dbo]
        ev(*grads, dh_in[-1])
    t["pass2"] = time.perf_counter() - t0
    nonfinite = int(sum(int((~mx.isfinite(g)).sum().item()) for g in grads + dh_in))
    toks = s * nrows
    total = t["indexer"] + t["pass1"] + t["pass2"]
    return {"S": s, "rows": nrows, "tokens": toks, "query_chunk": chunk, "expert_chunk": chunk_experts,
            "t_indexer_s": t["indexer"], "t_pass1_fwd_s": t["pass1"], "t_pass2_recompute_bwd_s": t["pass2"],
            "t_layer_total_s": total, "s_per_1k_tokens": total / toks * 1e3,
            "pass1": {k: p1[k] for k in ("t_decode", "t_routed", "t_read", "bytes_read", "evals")},
            "pass2": {k: STATS[k] - p1[k] for k in ("t_decode", "t_routed", "t_read", "bytes_read", "evals")},
            "peak_memory_gb": mx.get_peak_memory() / 1e9, "nonfinite": nonfinite, "h_absmax": h_absmax,
            "states": "real" if ENTRIES else "synthetic",
            "grad_norms_lora": [float(mx.linalg.norm(g).item()) for g in grads],
            "load1_after": benchlib.load1()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="2048,4096,6144")
    ap.add_argument("--rows", default="1,2")
    ap.add_argument("--query-chunk", type=int, default=128)
    ap.add_argument("--expert-chunk", type=int, default=8)
    ap.add_argument("--cache-limit-gb", type=float, default=2.0)
    ap.add_argument("--entries", default=None, help="dir of real prefix entries (state.safetensors + entry.json)")
    a = ap.parse_args()
    if a.entries:
        ENTRIES.extend(load_entries(a.entries))
    pack = Path(a.pack)
    mx.set_cache_limit(int(a.cache_limit_gb * 2**30))
    env = benchlib.environment(TREE)
    env.update(gpu_users_start=benchlib.gpu_users(), load1_start=benchlib.load1(), pack=str(pack),
               entries=[(n, Path(p).parent.name[:12]) for n, p in ENTRIES],
               MLX_METAL_GPU_ARCH=os.environ.get("MLX_METAL_GPU_ARCH"),
               arch_effective=mx.device_info().get("architecture"))
    exp_dec = stq.quant_from_config(str(pack / "config.json"), "expert_quant")
    trunk_dec = stq.quant_from_config(str(pack / "config.json"), "trunk_quant")
    usage = json.load(open(pack / "expert_usage.json"))["layers"][S1.LAYER]
    tr = S1.Trunk(str(pack / f"model-trunk-{S1.LAYER}.safetensors"), trunk_dec)
    banks = S1.RoutedBanks(str(pack / f"model-layer-{S1.LAYER}.safetensors"), exp_dec)
    res = {"trunk_decode_once_s": tr.t_decode_once, "cases": []}
    rng = np.random.default_rng(20261031)
    for s in [int(x) for x in a.lengths.split(",")]:
        for r in [int(x) for x in a.rows.split(",")]:
            case = run_case(tr, banks, usage, s, r, a.query_chunk, a.expert_chunk, rng)
            res["cases"].append(case)
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in case.items()
                              if k in ("S", "rows", "t_indexer_s", "t_pass1_fwd_s", "t_pass2_recompute_bwd_s",
                                       "peak_memory_gb", "load1_after", "nonfinite")}), flush=True)
            benchlib.write(Path(a.out), env, res)
    print(benchlib.write(Path(a.out), env, res))


if __name__ == "__main__":
    main()
