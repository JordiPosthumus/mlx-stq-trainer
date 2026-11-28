"""Op-level CPU-spec vs GPU-port diff inside chosen prefix layers (debug harness; reads only, writes --out).

Runs the CPU spec layers 0..max(--layers) for one row (the producer's exact path). In each chosen layer every GPU
sub-op is fed the CPU's own input to that op (exact copy), so each number is that op's OWN error:
  engram, hc_attn (pre/post/comb), x, wq_a, qr, q, window, compressor latent / index keys / shared_kv, indexer query /
  weights / selection / candidates, core, attention value (wo_a, wo_b), h_mid, hc_ffn, xf, router scores / top-6 /
  route weights, shared expert, routed + shared MoE output, h_out.

2026-11-27 (mini, pack 2.0, lp000012 3828 tokens, layers 1 / 2 / 3 / 14): bf16 ops bit-equal on >= 99.99% of the
elements (rel <= 3e-5), fp32 HC mixes rel ~1e-6, router scores rel 5e-8 with identical top-6, indexer selection and
candidates identical, MoE output rel ~2.5e-4 (bit-equal 98.6-99.2%: two cascaded bf16 roundings inside each expert).

  tools/with_gpu_lock.sh op-diff -- python tools/prefix/b20/mlx_b20_op_diff.py --key lp000012 --layers 1,2,3,14 \
      --view <unpadded view> --cpu-root <view-r2> --data <think16k> --spec ~/kforge-prefix/spec --out op.jsonl
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--key", required=True)
ap.add_argument("--layers", default="1,2,3")
ap.add_argument("--view", required=True, help="GPU view: unpadded aliases model-trunk-{L} / model-layer-{L}")
ap.add_argument("--cpu-root", required=True, help="the CPU producer's view (padded names only)")
ap.add_argument("--data", required=True, help="dir with rows.npz, sidecars/, entries/")
ap.add_argument("--spec", required=True)
ap.add_argument("--threads", type=int, default=12)
ap.add_argument("--out", required=True)
a = ap.parse_args()
want = sorted(int(x) for x in a.layers.split(","))

sys.path.insert(0, a.spec)
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "tools" / "prefix"))
sys.path.insert(0, str(TREE / "tools" / "prefix" / "b20"))
import torch  # noqa: E402

torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)
import mlx.core as mx  # noqa: E402
from dsv41 import hc as shc, prefix_cuda as pc, prefix_stq  # noqa: E402
from dsv41.engram import dequant_rows  # noqa: E402
from exl3_mlx.act_quant import quantize_activation  # noqa: E402
from exl3_mlx.block import Layer, expert_slots, gate_weights, shared_expert  # noqa: E402
from exl3_mlx.hc import hc_post, hc_pre, rms_norm  # noqa: E402
from exl3_mlx.prefix import engram_rows as er  # noqa: E402
from exl3_mlx.prefix.layers import (PrefixWeights, causal_indices, engram_forward, indexer_select_any,  # noqa: E402
                                    rope_pos)
from exl3_mlx.prefix.producer import MlxPrefixProducer, engram_rows_for  # noqa: E402
from exl3_mlx.sparse import core_forward, indexer_query_weights  # noqa: E402

root = Path(a.view)
config = c = json.loads((root / "config.json").read_text())["text_config"]
manifest = json.loads((root / "engram" / "engram-manifest.json").read_text())
token_map = er.load_token_map(root, config)
layout = er.layout_from_manifest(config, manifest)
msha = hashlib.sha256((root / "engram" / "engram-manifest.json").read_bytes()).hexdigest()
z = np.load(Path(a.data) / "rows.npz")
tok = z[f"row_{a.key}"].reshape(-1).astype(np.int64)
S = len(tok)
side = er.SidecarRows(Path(a.data) / "sidecars" / f"sidecar_{a.key}.npz", tok, token_map, config, layout, msha)
prefix_stq._sp.install()
import pair_major_swap  # noqa: E402

pair_major_swap.install_for_root(a.cpu_root)
import mlx_decode_swap  # noqa: E402

mlx_decode_swap.install("mlx")
prod = prefix_stq.StqPrefixProducer(Path(a.cpu_root), boundary=20, device="cpu")
gp = MlxPrefixProducer(str(root), config, globals_path=str(root / "model-globals.safetensors"),
                       engram_source=side, token_map=token_map, layout=layout, boundary=20)
hashes = er.hash_ids(tok.reshape(1, -1), token_map, config, layout)
eps = c["rms_norm_eps"]


def gather_cpu(layer):
    ids = np.asarray(hashes)[:, :, config["engram_layer_ids"].index(layer)]
    unique, inverse = np.unique(ids, return_inverse=True)
    value = dequant_rows(side.read_rows(layer, unique), torch.bfloat16)
    return value[torch.from_numpy(inverse.reshape(-1).astype(np.int64))].reshape(*ids.shape, 256)


def t2m(t):
    t = t.contiguous()
    if t.dtype == torch.bfloat16:
        return mx.array(t.view(torch.int16).numpy().view(np.uint16)).view(mx.bfloat16)
    if t.dtype == torch.int64:
        return mx.array(t.numpy().astype(np.int32))
    return mx.array(t.numpy())


def n_of(v):
    if isinstance(v, torch.Tensor):
        v = v.contiguous()
        if v.dtype == torch.bfloat16:
            return (v.view(torch.int16).numpy().view(np.uint16).astype(np.uint32) << 16).view(np.float32), "bf16"
        return v.numpy(), str(v.dtype)
    if v.dtype == mx.bfloat16:
        return (np.array(v.view(mx.uint16)).astype(np.uint32) << 16).view(np.float32), "bf16"
    return np.array(v), str(v.dtype)


def cmp(name, g, ref, rec):
    gn, gd = n_of(g)
    rn, rd = n_of(ref)
    gn = gn.reshape(rn.shape) if gn.size == rn.size else gn
    if gn.shape != rn.shape:
        rec[name] = {"shape": [list(gn.shape), list(rn.shape)]}
        return
    if not np.issubdtype(rn.dtype, np.floating):
        rec[name] = {"equal": bool(np.array_equal(gn, rn)), "frac_eq": round(float(np.mean(gn == rn)), 5)}
        return
    d = np.abs(gn.astype(np.float64) - rn.astype(np.float64))
    nr = np.linalg.norm(rn.astype(np.float64))
    rec[name] = {"dt": [gd, rd], "bit_eq": round(float(np.mean(gn == rn)), 5),
                 "rel": float(np.linalg.norm(gn.astype(np.float64) - rn.astype(np.float64)) / max(nr, 1e-30)),
                 "max_abs": float(d.max()), "ref_absmax": float(np.abs(rn).max())}


def topk_rows_diff(g, ref):
    gs, rs = np.sort(np.array(g), -1), np.sort(ref.numpy(), -1)
    return int(np.sum(np.any(gs != rs, -1)))


out = open(a.out, "w")
state = prod.initial_state(tok)
for i in range(max(want) + 1):
    block = prod.build_layer(i)
    eng = gather_cpu(i) if i in config["engram_layer_ids"] else None
    if i in want:
        rec = {"layer": i, "S": S}
        W = PrefixWeights(str(root), i, config, gp.trunk_dec, gp.expert_dec)
        B = W.base
        h, pre, kv = state
        h0 = h
        # ---- engram
        if block.engram is not None:
            h_c = block.engram(h, eng)
            h_g = engram_forward(W, t2m(h[0]), engram_rows_for(side, i, hashes, config))
            cmp("engram_h", h_g, h_c[0], rec)
            h = h_c
        # ---- attention HC + input
        ap_c, post_c, comb_c = block.attn_hc(h)
        ap_g, post_g, comb_g = B.hc_attn(t2m(h[0]))
        cmp("hc_attn_pre", ap_g, ap_c[0], rec); cmp("hc_attn_post", post_g, post_c[0], rec)
        cmp("hc_attn_comb", comb_g, comb_c[0], rec)
        x_c = shc.rms_norm(shc.hc_pre(h, pre), block.attn_norm, eps)
        x_g = rms_norm(hc_pre(t2m(h[0]), t2m(pre[0])), B.attn_norm, eps)
        cmp("x", x_g, x_c[0], rec)
        att = block.attention
        xm = t2m(x_c[0])
        comp = bool(W.ratio)
        pos = np.arange(S)
        qr_c, q_c = att.query(x_c)
        wq_a_g = B.wq_a(xm)
        cmp("wq_a_out", wq_a_g, att.linears["wq_a"](x_c)[0], rec)
        qr_g = rms_norm(wq_a_g, B.q_norm, eps)
        cmp("qr", qr_g, qr_c[0], rec)
        q_g = rope_pos(B.wq_b(t2m(qr_c[0])).reshape(S, c["num_attention_heads"], c["head_dim"]), pos, c,
                       compressed=comp)
        cmp("q", q_g, q_c[0], rec)
        win_c = att.window_kv(x_c)
        win_g = quantize_activation(rope_pos(rms_norm(B.wkv(xm), B.kv_norm, eps), pos, c, compressed=comp), "fp8")
        cmp("window", win_g, win_c[0], rec)
        shared_kv, index_keys, selected, candidates = kv
        if att.compressor is not None:
            lat_c = att.compressed_latent(x_c)
            if W.ratio == 1:
                lat_g = W.comp_wkv(xm)
            else:
                end = S - S % W.ratio
                x32 = xm.astype(mx.float32)
                v = W.comp_wkv.f32(x32)[:end].reshape(end // W.ratio, W.ratio, c["head_dim"])
                gg = W.comp_wgate.f32(x32)[:end].reshape(end // W.ratio, W.ratio, c["head_dim"])
                lat_g = mx.sum(v * mx.softmax(gg, axis=1, precise=True), axis=1).astype(xm.dtype)
            lat_g = rms_norm(lat_g, W.comp_norm, eps)
            cmp("comp_latent", lat_g, lat_c[0], rec)
            cpos = np.arange(lat_c.shape[1]) * W.ratio
            latm = t2m(lat_c[0])
            if att.indexer is not None:
                index_keys = att.indexer.keys(lat_c)
                ik_g = quantize_activation(rope_pos(rms_norm(W.idx_wk(latm), W.idx_k_norm, eps), cpos, c,
                                                    compressed=True), "fp4_e8m0")
                cmp("index_keys", ik_g, index_keys[0], rec)
            shared_kv = att.compress(lat_c)
            skv_g = quantize_activation(rope_pos(latm, cpos, c, compressed=comp), "fp4")
            cmp("shared_kv", skv_g, shared_kv[0], rec)
        if W.ratio:
            if att.indexer is not None:
                iq_c, iw_c = att.indexer.query_and_weights(x_c, qr_c)
                iq_g, iw_g = indexer_query_weights(xm, t2m(qr_c[0]), B.iq_b, B.idx_w, c)
                cmp("idx_query", iq_g, iq_c[0], rec); cmp("idx_weights", iw_g, iw_c[0], rec)
                sel_c, cand_c = att.indexer.select(iq_c, iw_c, index_keys, candidates)
                sel_g, cand_g = indexer_select_any(W, t2m(iq_c[0]), t2m(iw_c[0]), t2m(index_keys[0]),
                                                   t2m(candidates[0]))
                cmp("selected", sel_g, sel_c[0], rec); cmp("candidates", cand_g, cand_c[0], rec)
                selected, candidates = sel_c, cand_c
            elif selected.shape[-1] == 0:
                selected = att.ops.causal_indices(1, S, shared_kv.shape[1], W.ratio)
                cmp("selected_causal", causal_indices(S, shared_kv.shape[1], W.ratio), selected[0], rec)
            akv, asel = shared_kv, selected
        else:
            akv = torch.zeros((1, 0, c["head_dim"]), dtype=x_c.dtype)
            asel = torch.zeros((1, S, 0), dtype=torch.int32)
        core_c = att.ops.sparse_latent_attention(q_c, win_c, akv, asel, att.sink, window_size=c["sliding_window"])
        core_g = core_forward(t2m(q_c[0]), t2m(win_c[0]), t2m(akv[0]), t2m(asel[0]), B.sink, c["sliding_window"], 16)
        cmp("core", core_g, core_c[0], rec)
        val_c = att.output(core_c)
        o = quantize_activation(rope_pos(t2m(core_c[0]), pos, c, compressed=comp, inverse=True).reshape(
            S, c["o_groups"], -1), "fp8")
        oa = mx.concatenate([B.wo_a[gi](o[:, gi]) for gi in range(c["o_groups"])], axis=-1)
        val_g = B.wo_b(oa)
        cmp("attn_value", val_g, val_c[0], rec)
        hm_c = shc.hc_post(val_c, h, post_c, comb_c)
        hm_g = hc_post(t2m(val_c[0]), t2m(h[0]), t2m(post_c[0]), t2m(comb_c[0]))
        cmp("h_mid", hm_g, hm_c[0], rec)
        # ---- FFN
        fp_c, post2_c, comb2_c = block.ffn_hc(hm_c)
        fp_g, post2_g, comb2_g = B.hc_ffn(t2m(hm_c[0]))
        cmp("hc_ffn_pre", fp_g, fp_c[0], rec); cmp("hc_ffn_post", post2_g, post2_c[0], rec)
        cmp("hc_ffn_comb", comb2_g, comb2_c[0], rec)
        xf_c = shc.rms_norm(shc.hc_pre(hm_c, ap_c), block.ffn_norm, eps)
        xf_g = rms_norm(hc_pre(t2m(hm_c[0]), t2m(ap_c[0])), B.ffn_norm, eps)
        cmp("xf", xf_g, xf_c[0], rec)
        moe = block.moe.moe
        flat = xf_c.reshape(-1, xf_c.shape[-1])
        sc_c = moe.gate.scores(flat)
        xfm = t2m(flat)
        sc_g = B.gate.scores(xfm)
        cmp("router_scores", sc_g, sc_c, rec)
        w_c, idx_c = moe.gate(flat)
        idx_g = B.gate.select(t2m(sc_c))
        rec["router_idx_rows_diff_same_scores"] = topk_rows_diff(idx_g, idx_c)
        rec["router_idx_rows_diff_own_scores"] = topk_rows_diff(B.gate.select(sc_g), idx_c)
        w_g = gate_weights(B, xfm, t2m(idx_c))
        cmp("route_weights", w_g, w_c, rec)
        moe_c = pc.group_moe(moe, [xf_c], bank=prod.bank, depth=prod.depth, batched=False)[0]
        sh_c = moe.shared_expert(flat)
        sh_g = shared_expert(B, xfm)
        cmp("shared_expert", sh_g, sh_c, rec)
        layer = Layer(B, scale=0.0)
        slots = [expert_slots(idx_c.numpy(), layer.n_exp)]
        routed_g = layer._moe_forward(slots, [xfm], [t2m(w_c)])[0]
        moe_g = (routed_g + sh_g.astype(mx.float32)).astype(xfm.dtype)
        cmp("moe_out", moe_g, moe_c[0], rec)
        ho_g = hc_post(t2m(moe_c[0]), t2m(hm_c[0]), t2m(post2_c[0]), t2m(comb2_c[0]))
        ho_c = shc.hc_post(moe_c, hm_c, post2_c, comb2_c)
        cmp("h_out", ho_g, ho_c[0], rec)
        print(json.dumps(rec), flush=True)
        out.write(json.dumps(rec) + "\n")
        out.flush()
        del W, B
        mx.clear_cache()
        state = (h0, pre, kv)
    state = pc.layer_major_step(block, [state], None if eng is None else [eng], device="cpu", state_device="cpu",
                                bank=prod.bank, depth=prod.depth, consume=True, batched=False)[0]
    del block
    prod.bank.discard()
out.close()
