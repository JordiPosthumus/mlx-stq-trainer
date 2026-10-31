"""Teacher-forced per-layer parity of the MLX prefix layers against CPU-spec dumps (review F2/T2).

For each dumped layer L (cpu_spec_ref.py wrote R1_in_L{L} = the spec's input state to layer L and R1_out_L{L} = its
output + router scores/indices + indexer scores): feed the spec INPUT into the MLX layer (group of one row) and
compare the MLX output with the spec output:
  h / pre: fraction of differing bf16 elements, max |Δ| in bf16 ulps, mean/max per-token rel-L2;
  kv0 / kv1 (when this layer writes them): same; kv2 selected: per-query set equality, flips; kv3 candidates: bytes;
  router: per-token top-6 set equality; every flip traced with the score gap at the 6/7 boundary (biased scores) —
  a flip at gap 0 is a tie-policy failure; indexer flips traced with the spec's index scores.

  python tf_parity.py --dumps OUT/m1c --mlxview VIEW --root ROOTVIEW --rows m1_rows.npz --sidecars DIR \
      --layers 0,1,2,3,20 --out parity.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def bf16_ulps(a_bits: np.ndarray, b_bits: np.ndarray) -> np.ndarray:
    """|ulp distance| between bf16 bit patterns (sign-magnitude to ordered int)."""
    def ordered(u):
        u = u.astype(np.int32)
        return np.where(u & 0x8000, -(u & 0x7FFF), u & 0x7FFF)
    return np.abs(ordered(a_bits) - ordered(b_bits))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--mlxview", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--sidecars", required=True)
    ap.add_argument("--layers", default="0,1,2,3,20")
    ap.add_argument("--src", default=str(Path(__file__).resolve().parents[2] / "src"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.src)
    import mlx.core as mx
    from exl3_mlx import stq
    from exl3_mlx.prefix import engram_rows as er
    from exl3_mlx.prefix.layers import PrefixWeights, prefix_layer_group
    from exl3_mlx.prefix.producer import engram_rows_for
    from exl3_mlx.prefix.writer import load_safetensors

    root = Path(a.root)
    config = json.loads((root / "config.json").read_text())["text_config"]
    manifest = json.loads((root / "engram" / "engram-manifest.json").read_text())
    token_map = er.load_token_map(root, config)
    layout = er.layout_from_manifest(config, manifest)
    import hashlib
    msha = hashlib.sha256((root / "engram" / "engram-manifest.json").read_bytes()).hexdigest()
    R1 = np.load(a.rows)["R1"].reshape(-1)
    side = er.SidecarRows(Path(a.sidecars) / "sidecar_R1.npz", R1, token_map, config, layout, msha)
    hashes = er.hash_ids(R1.reshape(1, -1), token_map, config, layout)
    cfgp = f"{a.mlxview}/config.json"
    tdec, edec = stq.quant_from_config(cfgp, "trunk_quant"), stq.quant_from_config(cfgp, "expert_quant")
    results = {}
    for L in [int(x) for x in a.layers.split(",")]:
        din = load_safetensors(Path(a.dumps) / f"R1_in_L{L:02d}.safetensors")
        dout = load_safetensors(Path(a.dumps) / f"R1_out_L{L:02d}.safetensors")
        h = mx.array(din["h"][0]).view(mx.bfloat16)
        pre = mx.array(din["pre"][0])
        st = {"shared_kv": mx.array(din["kv0"][0]).view(mx.bfloat16), "index_keys": mx.array(din["kv1"][0]).view(mx.bfloat16),
              "selected": mx.array(din["kv2"][0]), "candidates": mx.array(din["kv3"][0])}
        W = PrefixWeights(a.mlxview, L, config, tdec, edec)
        eng = [engram_rows_for(side, L, hashes, config)] if L in config["engram_layer_ids"] else None
        hs, pres, idxs = prefix_layer_group(W, [h], [pre], [st], eng)
        r = {}
        hb, sh = np.array(hs[0].view(mx.uint16)), dout["h"][0]
        u = bf16_ulps(hb, sh)
        hf = np.array(hs[0].astype(mx.float32)).reshape(hb.shape[0], -1)
        sf = (sh.astype(np.uint32) << 16).view(np.float32).reshape(hb.shape[0], -1)
        rel = np.linalg.norm(hf - sf, axis=1) / np.maximum(np.linalg.norm(sf, axis=1), 1e-30)
        r["h"] = {"frac_diff": float((u > 0).mean()), "max_ulp": int(u.max()), "frac_gt1ulp": float((u > 1).mean()),
                  "rel_mean": float(rel.mean()), "rel_max": float(rel.max())}
        pm, ps = np.array(pres[0]), dout["pre"][0]
        r["pre"] = {"max_abs": float(np.abs(pm - ps).max()), "rel_max": float((np.abs(pm - ps) / np.maximum(np.abs(ps), 1e-30)).max())}
        for k, name in (("shared_kv", "kv0"), ("index_keys", "kv1")):
            mine = np.array(st[k].view(mx.uint16)) if st[k].size else np.zeros((0,), np.uint16)
            spec = dout[name][0]
            if mine.shape == spec.shape and spec.size:
                uu = bf16_ulps(mine, spec)
                r[name] = {"frac_diff": float((uu > 0).mean()), "max_ulp": int(uu.max())}
            else:
                r[name] = {"shape_mine": list(mine.shape), "shape_spec": list(spec.shape)}
        sm, ss = np.sort(np.array(st["selected"]), axis=-1), np.sort(dout["kv2"][0], axis=-1)
        if sm.shape == ss.shape:
            flips = np.where((sm != ss).any(axis=-1))[0]
            r["selected"] = {"queries": int(sm.shape[0]), "flip_queries": int(len(flips)), "first_flips": flips[:5].tolist()}
        else:
            r["selected"] = {"shape_mine": list(sm.shape), "shape_spec": list(ss.shape)}
        km, ks = np.array(st["candidates"]), dout["kv3"][0]
        r["candidates_equal"] = bool(km.shape == ks.shape and np.array_equal(km, ks))
        if "gate_indices" in dout:
            gi_m = np.sort(np.array(idxs[0]), axis=-1)
            gi_s = np.sort(dout["gate_indices"], axis=-1)
            flips = np.where((gi_m != gi_s).any(axis=-1))[0]
            gaps = []
            if len(flips) and "gate_scores" in dout:
                bias = np.array(W.base.gate.bias.astype(mx.float32))
                biased = dout["gate_scores"] + bias
                srt = -np.sort(-biased[flips], axis=-1)
                gaps = (srt[:, 5] - srt[:, 6]).tolist()
            r["router"] = {"tokens": int(gi_m.shape[0]), "flip_tokens": int(len(flips)),
                           "flip_gaps": gaps[:20], "zero_gap_flips": int(sum(g == 0 for g in gaps))}
        results[L] = r
        print(L, json.dumps(r), flush=True)
        del W
        mx.clear_cache()
    Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
