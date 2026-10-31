"""Build STQ decode / frozen-linear fixtures from the PyTorch spec (dsv41/stq.py, dsv41/exl3.py).

Run on a host with torch and the sushi pack (the Studio), CPU only:
  /opt/homebrew/anaconda3/bin/python3 tools/make_stq_fixtures.py --pack <pack> --dsv41 ~/experiments/dsv41-wide \
      --out fixtures/stq [--big fixtures/big]

Writes small .npz cases (committed) and optional full-size cases (--big, not committed):
- real banks: every rate group of layers 36-39's routed gate/down proj (bank 0), trunk spec1 projections of layer
  36; each sliced to a corner of tiles (tiles are independent, so a slice is a valid trellis) and decoded with
  decode_ref (independent per-bit path) — and checked equal to decode_lut;
- synthetic: random bitstreams for every admitted n of every table;
- linear: x, y = exl3_base(x, M, suh, svh) and dx = exl3_base(g, M, suh, svh, transpose=True) in fp32 on sliced real
  banks (128-multiples, so the block Hadamard stays valid);
- luts: the fp16 LUT bits per (table, n) used, plus each table's digest.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--dsv41", required=True, help="tree that contains the dsv41 package")
    ap.add_argument("--out", required=True)
    ap.add_argument("--big", default=None)
    ap.add_argument("--seed", type=int, default=20261031)
    a = ap.parse_args()
    sys.path.insert(0, a.dsv41)
    import torch
    torch.set_num_threads(2)
    from dsv41 import stq, exl3

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pack = Path(a.pack)
    cfg = json.load(open(pack / "config.json"))
    exp_dec = stq.StqDecode.from_block(cfg["expert_quant"])
    trunk_dec = stq.StqDecode.from_block(cfg["trunk_quant"])
    rng = np.random.default_rng(a.seed)
    manifest = {"source": "dsv41 at " + str(Path(a.dsv41).resolve()), "seed": a.seed,
                "dsv41_stq_sha256": hashlib.sha256(Path(a.dsv41, "dsv41", "stq.py").read_bytes()).hexdigest(),
                "spec_pin": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                             for f in sorted(Path(a.dsv41, "dsv41").glob("*.py"))},
                "cases": []}

    def save(name, **arrs):
        np.savez_compressed(out / f"{name}.npz", **arrs)
        manifest["cases"].append(name)

    def check_lut_vs_ref(packed_t, dec):
        ref = stq.decode_ref(packed_t, dec)
        lut = stq.decode_lut(packed_t, dec)
        assert torch.equal(ref.view(torch.int16), lut.view(torch.int16)), "spec self-check failed"
        return ref

    # tables: digests + LUT bits for every table/n
    digests = {name: stq.table_digest(t) for name, t in stq.TABLES.items()}
    manifest["digests"] = digests

    # real routed banks, layers 36-39, every group, bank 0, gate + down (sliced corner 8x8 tiles)
    for layer in (36, 37, 38, 39):
        shard = str(pack / f"model-layer-{layer}.safetensors")
        sizes = stq.layer_group_sizes(shard, layer)
        for g in range(len(sizes)):
            for proj in ("gate_proj", "down_proj"):
                base = f"model.layers.{layer}.mlp.switch_mlp.{proj}.g{g}"
                packed, su, sv = stq.read_stq_linear(shard, base, 0)
                n = packed.shape[-1]
                sl = packed[:8, :8].contiguous()
                ref = check_lut_vs_ref(sl, exp_dec)
                save(f"real_L{layer}_{proj}_g{g}_n{n}", packed=sl.numpy(), M_bits=ref.view(torch.int16).numpy(),
                     codebook=np.array("pair1"), table=np.array(exp_dec.table), window=np.array(exp_dec.window))
                if layer == 36 and proj == "gate_proj" and a.big:
                    big = Path(a.big)
                    big.mkdir(parents=True, exist_ok=True)
                    full = stq.decode_lut(packed, exp_dec)
                    np.savez(big / f"full_L36_gate_g{g}_n{n}.npz", packed=packed.numpy(),
                             M_bits=full.view(torch.int16).numpy(), suh=su.numpy(), svh=sv.numpy(),
                             table=np.array(exp_dec.table), window=np.array(exp_dec.window))

    # real trunk projections (spec1 w15), layer 36, sliced
    tshard = str(pack / "model-trunk-36.safetensors")
    for base in ("layers.36.attn.wq_a", "layers.36.attn.wkv", "layers.36.attn.wq_b", "layers.36.attn.wo_b",
                 "layers.36.ffn.shared_experts.w1", "layers.36.ffn.shared_experts.w2", "layers.36.attn.wo_a",
                 "layers.36.attn.indexer.wq_b"):
        packed, su, sv = stq.read_stq_linear(tshard, base, 0)
        n = packed.shape[-1]
        sl = packed[:8, :8].contiguous()
        ref = check_lut_vs_ref(sl, trunk_dec)
        save(f"real_{base.replace('.', '_')}_n{n}", packed=sl.numpy(), M_bits=ref.view(torch.int16).numpy(),
             codebook=np.array(trunk_dec.codebook), table=np.array(trunk_dec.table),
             window=np.array(trunk_dec.window))

    # synthetic random bitstreams: every admitted n of every table, odd tile counts
    for tname, t in stq.TABLES.items():
        windows = [t.window] if t.window else [15, 16, 12]
        for w in windows:
            dec = stq.StqDecode(t.codebook, w, tname)
            for n in sorted(t.rows):
                tk, tn = (1, 1) if n % 3 == 0 else (3, 5)
                p = torch.from_numpy(rng.integers(-32768, 32767, size=(tk, tn, n), dtype=np.int16))
                ref = check_lut_vs_ref(p, dec)
                save(f"syn_{tname}_w{w}_n{n}", packed=p.numpy(), M_bits=ref.view(torch.int16).numpy(),
                     codebook=np.array(t.codebook), table=np.array(tname), window=np.array(w))

    # frozen linear fp32 parity on sliced real banks (16x16 tiles = 256x256)
    for name, shard, base, dec in (
            ("lin_routed_L36_g0_gate", str(pack / "model-layer-36.safetensors"),
             "model.layers.36.mlp.switch_mlp.gate_proj.g0", exp_dec),
            ("lin_trunk_L36_wq_a", tshard, "layers.36.attn.wq_a", trunk_dec)):
        packed, su, sv = stq.read_stq_linear(shard, base, 0)
        sl = packed[:16, :16].contiguous()
        k, nout = sl.shape[0] * 16, sl.shape[1] * 16
        m = stq.decode_ref(sl, dec)
        suh, svh = su[:k].clone(), sv[:nout].clone()
        x = torch.from_numpy(rng.standard_normal((5, k)).astype(np.float32))
        g = torch.from_numpy(rng.standard_normal((5, nout)).astype(np.float32))
        y = exl3.exl3_base(x, m.to(torch.float32), suh, svh)
        dx = exl3.exl3_base(g, m.to(torch.float32), suh, svh, transpose=True)
        save(name, packed=sl.numpy(), M_bits=m.view(torch.int16).numpy(), suh=suh.numpy(), svh=svh.numpy(),
             x=x.numpy(), y=y.numpy(), g=g.numpy(), dx=dx.numpy(), codebook=np.array(dec.codebook),
             table=np.array(dec.table), window=np.array(dec.window))

    json.dump(manifest, open(out / "MANIFEST.json", "w"), indent=1)
    print(f"{len(manifest['cases'])} cases -> {out}")


if __name__ == "__main__":
    main()
