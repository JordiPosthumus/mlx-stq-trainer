"""Spec fixtures for exl3_mlx.rope / exl3_mlx.sparse (P1.3), from the pinned dsv41 attention.py + sparse.py run on
torch CPU with the pack's real text_config:
  rope      cos/sin table sha256 (both regimes, 1<<17 positions) + rope(x) at starts across the table edge
  core      sparse_attention_forward/backward (q/window/compressed bf16, real D=512, window 32 and 128)
  select    select_index_scores on scores with planted ties + packed candidates (consumer path)
  indexer   FrozenIndexer.select for layer 36 (consumer of layer 20's candidates), topk 8 and the real 512
Arrays are stored as raw bits (.npz).
  python tools/make_attn_fixtures.py --spec-root ~/experiments/dsv41-wide --pack <pack> --out fixtures/attn"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

KEYS = ["index_n_heads", "index_head_dim", "index_topk", "compress_ratios", "candidate_block_size",
        "candidate_source_layer_id", "candidate_topk_blocks", "index_source_layer_ids", "kv_source_layer_ids",
        "sliding_window", "qk_rope_head_dim", "rope_theta", "compress_rope_theta", "rope_scaling", "head_dim"]


def bits(t):
    t = t.detach().contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16).numpy()
    if t.dtype == torch.float32:
        return t.view(torch.int32).numpy()
    return t.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-root", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.spec_root).expanduser()
    sys.path.insert(0, str(root))
    import dsv41.attention as A
    import dsv41.sparse as S
    from dsv41.act_quant import quantize_activation
    cfg_full = json.loads((Path(a.pack).expanduser() / "config.json").read_text())["text_config"]
    cfg = {k: cfg_full[k] for k in KEYS}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(36)
    man = {"spec_sha256": {f: hashlib.sha256((root / "dsv41" / f).read_bytes()).hexdigest()
                           for f in ("attention.py", "sparse.py", "act_quant.py")}, "config": cfg, "cases": {}}

    # rope tables + applied
    for comp in (False, True):
        c, s = A._cos_sin_f64(A._rope_key(cfg, comp), torch.arange(1 << 17))
        man[f"rope_table_sha256_{'c' if comp else 'u'}"] = [hashlib.sha256(bits(c).tobytes()).hexdigest(),
                                                            hashlib.sha256(bits(s).tobytes()).hexdigest()]
    rope = {}
    x = (torch.randn(40, 3, 512, generator=g) * 4).to(torch.bfloat16)
    x32 = torch.randn(40, 3, 512, generator=g) * 4
    rope["x_bf16"], rope["x_fp32"] = bits(x), bits(x32)
    for start in (0, 4093, 131060, 200000):
        for comp in (False, True):
            for inv in (False, True):
                pos = torch.arange(start, start + 40)
                for tag, xx in (("bf16", x), ("fp32", x32)):
                    y = A.rope(xx[None], pos, cfg, compressed=comp, inverse=inv)[0]
                    rope[f"y_{tag}_{start}_{int(comp)}_{int(inv)}"] = bits(y)
    np.savez(out / "rope.npz", **rope)

    # sparse core
    core = {}
    s_len, h, d, c_len, k = 80, 8, 512, 40, 16
    q = (torch.randn(s_len, h, d, generator=g) * 2).to(torch.bfloat16)
    win = torch.randn(s_len, d, generator=g).to(torch.bfloat16)
    comp = torch.randn(c_len, d, generator=g).to(torch.bfloat16)
    sel = torch.randint(0, c_len, (s_len, k), generator=g)
    sel = torch.sort(torch.where(torch.rand(s_len, k, generator=g) < 0.25, torch.full_like(sel, c_len + 10), sel),
                     dim=-1).values
    sel = torch.where(sel >= c_len, -1, sel).to(torch.int32)
    sink = torch.randn(h, generator=g)
    cot = torch.randn(s_len, h, d, generator=g).to(torch.bfloat16)
    core.update(q=bits(q), window=bits(win), compressed=bits(comp), selected=sel.numpy(), sink=bits(sink),
                cot=bits(cot))
    for ws in (32, 128):
        o = S.sparse_attention_forward(q[None], win[None], comp[None], sel[None], sink, ws, 16)[0]
        dq, dw, dc, ds = S.sparse_attention_backward(cot[None], q[None], win[None], comp[None], sel[None], sink, ws,
                                                     16, needs=(True, True, True, True))
        core.update({f"out_{ws}": bits(o), f"dq_{ws}": bits(dq[0]), f"dwindow_{ws}": bits(dw[0]),
                     f"dcompressed_{ws}": bits(dc[0]), f"dsink_{ws}": bits(ds)})
    np.savez(out / "core.npz", **core)

    # select_index_scores (consumer path, candidates given)
    sl = {}
    qn, e, bs = 64, 600, cfg["candidate_block_size"]
    sc = torch.randint(-6, 7, (qn, e), generator=g).to(torch.float32) / 4  # many exact ties
    vis = torch.randint(0, e + 1, (qn,), generator=g)
    vis[0], vis[1] = 0, e
    keep = torch.rand(qn, (e + bs - 1) // bs, generator=g) < 0.6
    cand = S.pack_candidate_blocks(keep)
    sl.update(scores=bits(sc), visible=vis.numpy(), candidates=cand.numpy())
    for topk in (8, 64, 512):
        sl[f"sel_cand_{topk}"] = S.select_index_scores(sc[None], vis, topk=topk, block_size=bs,
                                                       candidates=cand[None])[0][0].numpy()
        sl[f"sel_nocand_{topk}"] = S.select_index_scores(sc[None], vis, topk=topk, block_size=bs)[0][0].numpy()
    sl["mask"] = S.candidate_mask(cand, e, bs).numpy()
    np.savez(out / "select.npz", **sl)

    # FrozenIndexer.select, layer 36 (consumer)
    ix = {}
    for name, (s_len, c_len, topk) in {"small": (48, 48, 8), "real": (96, 700, 512)}.items():
        hh, dd = cfg["index_n_heads"], cfg["index_head_dim"]
        qq = quantize_activation((torch.randn(s_len, hh, dd, generator=g) * 3).to(torch.bfloat16), "fp4_e8m0")
        kk = quantize_activation((torch.randn(c_len, dd, generator=g) * 2).to(torch.bfloat16), "fp4_e8m0")
        ww = (torch.randn(s_len, hh, generator=g) * 0.5).to(torch.bfloat16).to(torch.float32)
        keep = torch.rand(s_len, (c_len + bs - 1) // bs, generator=g) < 0.5
        cc = S.pack_candidate_blocks(keep)
        icfg = dict(cfg, index_topk=topk)
        fi = S.FrozenIndexer(36, icfg, {"wq_b": None, "weights_proj": None})
        res = fi.select(qq[None], ww[None], kk[None], cc[None])
        selected = res[0] if isinstance(res, tuple) else res
        ix.update({f"{name}_query": bits(qq), f"{name}_keys": bits(kk), f"{name}_weights": bits(ww),
                   f"{name}_candidates": cc.numpy(), f"{name}_selected": selected[0].numpy(),
                   f"{name}_topk": np.array(topk)})
    np.savez(out / "indexer.npz", **ix)
    for f in ("rope", "core", "select", "indexer"):
        man["cases"][f] = hashlib.sha256((out / f"{f}.npz").read_bytes()).hexdigest()
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k != "config"}, indent=1))


if __name__ == "__main__":
    main()
