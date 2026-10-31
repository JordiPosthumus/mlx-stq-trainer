"""P1.3 exit (PLAN §17): the MLX trainer path vs the parity references (kforge tools/mac_trainer_parity), spec regime.

Per row: per-op taps of every layer 36..39 through the production segment functions (A1/A2/F1/gate/MoE), the real
layer-major Layer.forward chain (h_out / pre_out per layer, L36's recomputed selection), final.hidden, per-token NLL
and logprob_sum from the exact bf16 head, the manual low-mem Layer.backward chain from the head's d(nll_sum) (grad.*),
and the lora_scale=0 reference pass (logprob_sum_lora_scale0). Writes cand-<config>-<row>.safetensors in the refs'
key format (+ '<int key>.scores' for tie classification) and runs compare.py --regime spec on it.
  python tools/p13_exit.py --pack <pack> --refs <refs dir> --compare <compare.py> --out <dir> [--rows A_S256,...]
Run under tools/with_gpu_lock.sh on a shared host. MLX_METAL_GPU_ARCH=applegpu_g16s on M5 (non-NAX)."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
import benchlib  # noqa: E402
from exl3_mlx import stq  # noqa: E402
from exl3_mlx.act_quant import quantize_activation  # noqa: E402
from exl3_mlx.block import A1, A2, F1, F2, Layer, LayerWeights, expert_slots, lora_apply, shared_expert  # noqa: E402
from exl3_mlx.hc import final_collapse, hc_pre, rms_norm  # noqa: E402
from exl3_mlx.precision import require_tier_a  # noqa: E402
from exl3_mlx.rope import rope  # noqa: E402
from exl3_mlx.sparse import core_forward, indexer_query_weights, indexer_select  # noqa: E402
from exl3_mlx.suffix import head_dense, row_head  # noqa: E402

LAYERS = (36, 37, 38, 39)
SITES = ("wq_a", "wo_b")


def lora_for(adapter, layer):
    g = lambda s, p: adapter[f"blocks.{layer}.attn.linears.{s}.lora_{p}"].astype(mx.float32)
    return g("wq_a", "a"), g("wq_a", "b"), g("wo_b", "a"), g("wo_b", "b")


def taps(layer: Layer, h, pre, lora, state, scale):
    """Per-op values of one layer on one row, through the same segment functions the trainer runs."""
    W, c = layer.W, layer.W.config
    eps = c["rms_norm_eps"]
    aq, bq, ao, bo = lora
    s = h.shape[0]
    t = {}
    attn_pre, post, comb = W.hc_attn(h)
    x = rms_norm(hc_pre(h, pre), W.attn_norm, eps)
    wq_a = lora_apply(W.wq_a, x, aq, bq, scale)
    t.update(attn_hc_pre=attn_pre, attn_hc_post=post, attn_hc_comb=comb, attn_in=x, wq_a=wq_a,
             qr=rms_norm(wq_a, W.q_norm, eps), wkv=W.wkv(x))
    ld = {"wq_a": (aq, bq), "wo_b": (ao, bo)}
    q, window, _, _, _, x2, qr = A1(W, h, pre, ld, scale)
    t.update(q=q, window=window)
    sel = state["selected"][0]
    if W.index_source:
        query, iw = indexer_query_weights(x2, qr, W.iq_b, W.idx_w, c)
        sel, scores = indexer_select(query, iw, state["index_keys"][0], state["candidates"][0], c, W.layer,
                                     return_scores=True)
        t.update(indexer_query=query, indexer_weights=iw, **{"selected.scores": scores})
    t["selected"], t["candidates"] = sel, state["candidates"][0]
    core = core_forward(q, window, state["shared_kv"][0], sel, W.sink, c["sliding_window"], layer.qc)
    o = quantize_activation(rope(core, c, start=0, compressed=True, inverse=True).reshape(s, c["o_groups"], -1), "fp8")
    wo_a = mx.concatenate([W.wo_a[g](o[:, g]) for g in range(c["o_groups"])], axis=-1)
    h_mid = A2(W, core, h, post, comb, ld, scale)
    t.update(core=core, o_quant=o, wo_a=wo_a, attn_value=lora_apply(W.wo_b, wo_a, ao, bo, scale), h_mid=h_mid)
    xf, ffn_pre, post2, comb2 = F1(W, h_mid, attn_pre)
    gs = W.gate.scores(xf)
    idx = W.gate.select(gs)
    w = W.gate.combine(gs, idx)
    mx.eval(xf, idx, w)
    routed = layer._moe_forward([expert_slots(np.array(idx), layer.n_exp)], [xf], [w])[0]
    shared = shared_expert(W, xf)
    moe_out = (routed + shared.astype(mx.float32)).astype(xf.dtype)
    t.update(ffn_hc_pre=ffn_pre, ffn_hc_post=post2, ffn_hc_comb=comb2, ffn_in=xf, route_weights=w,
             route_indices=idx.astype(mx.int32), **{"route_indices.scores": gs + W.gate.bias},
             routed_sum_f32=routed, shared_expert=shared, moe_out=moe_out, h_out=F2(moe_out, h_mid, post2, comb2),
             pre_out=ffn_pre)
    mx.eval(*t.values())
    return t


def supervised_nll(hidden, head, ids, loss_start, chunk=32, want_logits=False):
    s_len = len(ids) - 1
    rows = hidden[loss_start - 1:s_len]
    tg = mx.array(np.asarray(ids[loss_start:], np.int32))
    nll, lse_all, tl_all, lg = [], [], [], []
    for r0 in range(0, rows.shape[0], chunk):
        lb = rows[r0:r0 + chunk] @ head.T  # bf16 logits (fp32 accumulation)
        logits = lb.astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1)
        tl = mx.take_along_axis(logits, tg[r0:r0 + chunk, None], axis=-1)[:, 0]
        mx.eval(lse, tl)
        nll.append(lse - tl), lse_all.append(lse), tl_all.append(tl)
        if want_logits:
            lg.append(lb)
    out = {"final.nll_per_token": mx.concatenate(nll), "final.logsumexp": mx.concatenate(lse_all),
           "final.target_logit": mx.concatenate(tl_all), "final.targets": tg}
    if want_logits:
        out["final.target_row_logits_bf16"] = mx.concatenate(lg)
    total = sum(float(x.sum().item()) for x in nll)  # fp32 chunk sums, float64 across chunks (spec)
    return out, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--compare", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="A_S256,B_S512,C_S1024")
    ap.add_argument("--config", default="default")
    ap.add_argument("--forced", action="store_true",
                    help="teacher forcing: every layer (and the head) starts from the REFERENCE's own input h/pre, so "
                         "rounding differences do not compound across layers (the synthetic states are chaotic); "
                         "the manual backward then runs on those activations. lora_scale0 stays chained.")
    ap.add_argument("--device", choices=("gpu", "cpu"), default="gpu",
                    help="cpu: MLX's CPU stream (Accelerate, the refs' BLAS summation order) - isolates order noise")
    a = ap.parse_args()
    tier = require_tier_a()
    if a.device == "cpu":
        mx.set_default_device(mx.cpu)
    pack, refs, out = Path(a.pack), Path(a.refs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((refs / "manifest.json").read_text())
    cfg = json.loads((pack / "config.json").read_text())["text_config"]
    trunk = stq.quant_from_config(str(pack / "config.json"), "trunk_quant")
    expert = stq.quant_from_config(str(pack / "config.json"), "expert_quant")
    t0 = time.perf_counter()
    weights = {L: LayerWeights(str(pack), L, cfg, trunk, expert) for L in LAYERS}
    head = head_dense(str(pack / "model-globals.safetensors"), trunk)
    norm_w = stq.read_tensor(str(pack / "model-globals.safetensors"), "norm.weight")
    mx.eval(head, norm_w)
    print(f"weights resident in {time.perf_counter() - t0:.1f}s; peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
    adapter = mx.load(str(refs / f"adapter-{a.config}-init.safetensors"))
    scale = 2.0  # alpha 32 / rank 16 (README)
    summary = {"env": benchlib.environment(TREE), "tier": tier, "device": a.device, "forced": a.forced, "rows": {}}
    for row in a.rows.split(","):
        name = f"ref-{a.config}-{row}"
        fmeta = manifest["files"][f"{name}.safetensors"] if "files" in manifest else manifest[f"{name}.safetensors"]
        sha = hashlib.sha256((refs / f"{name}.safetensors").read_bytes()).hexdigest()
        if sha != fmeta["sha256"]:
            raise SystemExit(f"{name}: sha256 {sha} != manifest {fmeta['sha256']}")
        ref = mx.load(str(refs / f"{name}.safetensors"))
        ids, ls = [int(x) for x in fmeta["tokens"]], int(fmeta["loss_start"])
        t_row = time.perf_counter()
        cand = {k: v for k, v in ref.items() if k.startswith("in.")}
        scalars = {}
        for lscale, tag in ((scale, "on"), (0.0, "ref")):
            state = {"shared_kv": [ref["in.shared_kv"][0]], "index_keys": [ref["in.index_keys"][0]],
                     "candidates": [ref["in.candidates"][0]], "selected": [ref["in.selected"][0]]}
            hs, pres, saved = [ref["in.h"][0]], [ref["in.pre"][0]], {}
            for L in LAYERS:
                if a.forced and tag == "on":
                    hs = [ref["in.h"][0] if L == LAYERS[0] else ref[f"L{L - 1}.h_out"][0]]
                    pres = [ref["in.pre"][0] if L == LAYERS[0] else ref[f"L{L - 1}.pre_out"][0]]
                layer = Layer(weights[L], lscale)
                lora = lora_for(adapter, L)
                if tag == "on":
                    for k, v in taps(layer, hs[0], pres[0], lora, state, lscale).items():
                        cand[f"L{L}.{k}"] = v if k.startswith(("route_", "routed_", "shared_", "selected.scores",
                                                               "route_indices.scores")) else v[None]
                outs, nxt, store = layer.forward(hs, pres, lora, state)
                saved[L] = (hs, pres, store, layer, lora)
                if tag == "on":
                    cand[f"L{L}.h_out"], cand[f"L{L}.pre_out"] = outs[0][None], nxt[0][None]
                    if L == 36:
                        cand["L36.selected"] = state["selected"][0][None]
                hs, pres = outs, nxt
            if a.forced and tag == "on":
                hs, pres = [ref[f"L{LAYERS[-1]}.h_out"][0]], [ref[f"L{LAYERS[-1]}.pre_out"][0]]
            hidden = final_collapse(hs[0], pres[0], norm_w, cfg["rms_norm_eps"])
            fin, total = supervised_nll(hidden, head, ids, ls, want_logits=(tag == "on" and row.startswith("A_")))
            if tag == "ref":
                scalars["logprob_sum_lora_scale0"] = -total
                continue
            cand.update(fin)
            cand["final.hidden"] = hidden
            scalars.update(logprob_sum=-total, n_supervised=len(ids) - ls, S=len(ids) - 1, loss_start=ls)
            t_b = time.perf_counter()
            _, _, dh, dpre = row_head(hs[0], pres[0], norm_w, cfg["rms_norm_eps"], ids, ls, head, grad_scale=1.0)
            d_out, d_pre = [dh], [dpre]
            for L in reversed(LAYERS):
                lh, lp, store, layer, lora = saved[L]
                d_out, d_pre, grads = layer.backward(lh, lp, lora, state, store, d_out, d_pre)
                for (site, part), gval in zip([(s_, p_) for s_ in SITES for p_ in ("a", "b")], grads):
                    cand[f"grad.blocks.{L}.attn.linears.{site}.lora_{part}"] = gval
            scalars["t_backward_s"] = time.perf_counter() - t_b
        scalars["t_row_s"] = time.perf_counter() - t_row
        path = out / f"cand-{a.config}-{row}.safetensors"
        mx.eval(*cand.values())
        mx.save_safetensors(str(path), cand, metadata={"scalars": json.dumps(scalars)})
        cmp_json = out / f"compare-{a.config}-{row}.json"
        r = subprocess.run([sys.executable, a.compare, str(refs / f"{name}.safetensors"), str(path), "--regime", "spec",
                            "--json", str(cmp_json)], capture_output=True, text=True)
        print(r.stdout[-6000:], flush=True)
        summary["rows"][row] = {"compare_exit": r.returncode, "scalars": scalars,
                                "peak_gb": mx.get_peak_memory() / 1e9}
        print(json.dumps({row: summary["rows"][row]}), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
