"""P1.3 exit diagnostics: each layer-36 op run on the REFERENCE's own inputs (so upstream rounding does not
propagate), compared with compare.py's metric for that key. A port bug shows up as an op that fails in isolation.
  python tools/p13_isolate.py --pack <pack> --refs <refs> --compare <compare.py> --out <dir> [--row A_S256] [--layer 36]"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
from exl3_mlx import stq  # noqa: E402
from exl3_mlx.act_quant import quantize_activation  # noqa: E402
from exl3_mlx.block import Layer, LayerWeights, expert_slots, lora_apply, shared_expert  # noqa: E402
from exl3_mlx.hc import hc_post, hc_pre, rms_norm  # noqa: E402
from exl3_mlx.rope import rope  # noqa: E402
from exl3_mlx.sparse import core_forward, indexer_query_weights, indexer_select  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("pack", "refs", "compare", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--row", default="A_S256")
    ap.add_argument("--layer", type=int, default=36)
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("cmp", a.compare)
    cmp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cmp)
    th = cmp.THRESH["spec"]
    pack, refs, L = Path(a.pack), Path(a.refs), a.layer
    cfg = json.loads((pack / "config.json").read_text())["text_config"]
    eps = cfg["rms_norm_eps"]
    W = LayerWeights(str(pack), L, cfg, stq.quant_from_config(str(pack / "config.json"), "trunk_quant"),
                     stq.quant_from_config(str(pack / "config.json"), "expert_quant"))
    layer = Layer(W, 2.0)
    ad = mx.load(str(refs / "adapter-default-init.safetensors"))
    g = lambda s_, p_: ad[f"blocks.{L}.attn.linears.{s_}.lora_{p_}"].astype(mx.float32)
    aq, bq, ao, bo = g("wq_a", "a"), g("wq_a", "b"), g("wo_b", "a"), g("wo_b", "b")
    refpath = str(refs / f"ref-default-{a.row}.safetensors")
    R = mx.load(refpath)
    raw, _ = cmp.read_safetensors(refpath)
    r = lambda k: R[f"L{L}.{k}"][0] if R[f"L{L}.{k}"].shape[0] == 1 else R[f"L{L}.{k}"]
    h = R["in.h"][0] if L == 36 else R[f"L{L - 1}.h_out"][0]
    pre = R["in.pre"][0] if L == 36 else R[f"L{L - 1}.pre_out"][0]
    s = h.shape[0]
    res = {}

    def check(key, val):
        val = val if R[f"L{L}.{key}"].shape[0] != 1 else val[None]
        mx.eval(val)
        b = np.array(val.astype(mx.float32)) if val.dtype in (mx.bfloat16, mx.float16) else np.array(val)
        out = cmp.compare_key(f"L{L}.{key}", raw[f"L{L}.{key}"], (b, "x"), th)
        res[key] = out
        print(("ok " if out["ok"] else "BAD"), key, {k: (round(v, 6) if isinstance(v, float) else v)
                                                     for k, v in out.items() if k not in ("key", "ok", "shape", "first_rows")},
              flush=True)

    attn_pre, post, comb = W.hc_attn(h)
    check("attn_hc_pre", attn_pre); check("attn_hc_post", post); check("attn_hc_comb", comb)
    check("attn_in", rms_norm(hc_pre(h, pre), W.attn_norm, eps))
    x = r("attn_in")
    check("wq_a", lora_apply(W.wq_a, x, aq, bq, 2.0))
    check("qr", rms_norm(r("wq_a"), W.q_norm, eps))
    check("q", rope(W.wq_b(r("qr")).reshape(s, cfg["num_attention_heads"], cfg["head_dim"]), cfg, start=0,
                    compressed=True))
    check("wkv", W.wkv(x))
    check("window", quantize_activation(rope(rms_norm(r("wkv"), W.kv_norm, eps), cfg, start=0, compressed=True), "fp8"))
    if W.index_source:
        query, iw = indexer_query_weights(x, r("qr"), W.iq_b, W.idx_w, cfg)
        check("indexer_query", query)
        check("indexer_weights", iw)
        sel, sc = indexer_select(r("indexer_query"), r("indexer_weights"), R["in.index_keys"][0],
                                 R["in.candidates"][0], cfg, L, return_scores=True)
        cmp.SCORES[f"L{L}.selected"] = np.array(sc)
        check("selected", sel)
    shared_kv = R["in.shared_kv"][0]
    check("core", core_forward(r("q"), r("window"), shared_kv, r("selected"), W.sink, cfg["sliding_window"], 16))
    check("o_quant", quantize_activation(rope(r("core"), cfg, start=0, compressed=True, inverse=True).reshape(
        s, cfg["o_groups"], -1), "fp8"))
    o = r("o_quant")
    check("wo_a", mx.concatenate([W.wo_a[i](o[:, i]) for i in range(cfg["o_groups"])], axis=-1))
    check("attn_value", lora_apply(W.wo_b, r("wo_a"), ao, bo, 2.0))
    check("h_mid", hc_post(r("attn_value"), h, r("attn_hc_post"), r("attn_hc_comb")))
    hm = r("h_mid")
    fp, p2, c2 = W.hc_ffn(hm)
    check("ffn_hc_pre", fp); check("ffn_hc_post", p2); check("ffn_hc_comb", c2)
    check("ffn_in", rms_norm(hc_pre(hm, r("attn_hc_pre")), W.ffn_norm, eps))
    xf = r("ffn_in")
    gs = W.gate.scores(xf)
    idx = W.gate.select(gs)
    check("route_indices", idx.astype(mx.int32))
    check("route_weights", W.gate.combine(gs, R[f"L{L}.route_indices"].astype(mx.uint32)))
    ri, rw = R[f"L{L}.route_indices"], R[f"L{L}.route_weights"]
    check("routed_sum_f32", layer._moe_forward([expert_slots(np.array(ri), layer.n_exp)], [xf], [rw])[0])
    check("shared_expert", shared_expert(W, xf))
    check("moe_out", (R[f"L{L}.routed_sum_f32"] + R[f"L{L}.shared_expert"].astype(mx.float32)).astype(mx.bfloat16))
    check("h_out", hc_post(r("moe_out"), hm, r("ffn_hc_post"), r("ffn_hc_comb")))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"isolate-L{L}-{a.row}.json").write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
