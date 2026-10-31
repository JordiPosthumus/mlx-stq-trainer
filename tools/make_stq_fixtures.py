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
    ap.add_argument("--entry", default=None, help="a 3090 prefix entry state.safetensors (real-magnitude rows)")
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

    # ---- R6 coverage (2026-10-31, REVIEW_MAC_TRAINER_P1 R6) ----
    def sliced_case(name, shard, base, bank, dec, tiles=(8, 8)):
        packed, su, sv = stq.read_stq_linear(shard, base, bank)
        sl = packed[:tiles[0], :tiles[1]].contiguous()
        ref = check_lut_vs_ref(sl, dec)
        save(name, packed=sl.numpy(), M_bits=ref.view(torch.int16).numpy(), codebook=np.array(dec.codebook),
             table=np.array(dec.table), window=np.array(dec.window), base=np.array(base), bank=np.array(bank))

    gshard = str(pack / "model-globals.safetensors")
    sliced_case("r6_head_n96", gshard, "head", 0, trunk_dec)
    full = {}
    def full_sha(tag, shard, base, bank, dec):
        packed, _, _ = stq.read_stq_linear(shard, base, bank)
        m = stq.decode_lut(packed, dec)
        full[tag] = {"shard": Path(shard).name, "base": base, "bank": bank, "shape": list(m.shape),
                     "n": int(packed.shape[-1]), "table": dec.table, "window": dec.window,
                     "sha256_f16_bits": hashlib.sha256(m.view(torch.int16).numpy().tobytes()).hexdigest()}
    full_sha("head_full", gshard, "head", 0, trunk_dec)
    expert_map = {}
    for layer in (36, 37, 38, 39):
        shard = str(pack / f"model-layer-{layer}.safetensors")
        sizes = stq.layer_group_sizes(shard, layer)
        expert_map[str(layer)] = {"group_sizes": sizes,
                                  "map": [list(stq.expert_bank(sizes, e)) for e in range(sum(sizes))]}
        for g, size in enumerate(sizes):
            bank = int(rng.integers(1, size)) if size > 1 else 0
            for proj in ("up_proj", "gate_proj", "down_proj"):
                sliced_case(f"r6_L{layer}_{proj}_g{g}_bank{bank}", shard,
                            f"model.layers.{layer}.mlp.switch_mlp.{proj}.g{g}", bank, exp_dec)
        if layer == 36:
            full_sha("L36_down_g0_bank1_full", shard, "model.layers.36.mlp.switch_mlp.down_proj.g0", 1, exp_dec)
            full_sha("L36_up_g3_bank5_full", shard, "model.layers.36.mlp.switch_mlp.up_proj.g3", 5, exp_dec)
    tsh = str(pack / "model-trunk-36.safetensors")
    for g in range(1, 8):
        sliced_case(f"r6_L36_wo_a_group{g}", tsh, "layers.36.attn.wo_a", g, trunk_dec)
    sliced_case("r6_L36_shexp_w3", tsh, "layers.36.ffn.shared_experts.w3", 0, trunk_dec)
    for layer in (37, 38, 39):
        ts = str(pack / f"model-trunk-{layer}.safetensors")
        for base in ("attn.wq_b", "attn.wo_b", "ffn.shared_experts.w2"):
            sliced_case(f"r6_L{layer}_{base.replace('.', '_')}", ts, f"layers.{layer}.{base}", 0, trunk_dec)
    manifest["full_decode_sha256"] = full
    manifest["expert_map"] = expert_map

    # real-K linear on real-magnitude rows (a 3090 entry's h stream 0), fp32 spec exl3_base on CPU
    if a.entry:
        from safetensors.torch import load_file
        st = load_file(a.entry)
        xr = st["h"][0, :64, 0].to(torch.float32)
        for name, shard, base, dec in (("lin_real_L36_gate_g0_bank0", str(pack / "model-layer-36.safetensors"),
                                        "model.layers.36.mlp.switch_mlp.gate_proj.g0", exp_dec),
                                       ("lin_real_L36_wq_a", tsh, "layers.36.attn.wq_a", trunk_dec)):
            packed, su, sv = stq.read_stq_linear(shard, base, 0)
            m = stq.decode_lut(packed, dec)
            y = exl3.exl3_base(xr, m.to(torch.float32), su, sv)
            g = torch.from_numpy(rng.standard_normal((xr.shape[0], m.shape[1])).astype(np.float32))
            dx = exl3.exl3_base(g, m.to(torch.float32), su, sv, transpose=True)
            np.savez_compressed(out / f"{name}.npz", x=xr.numpy(), y=y.numpy(), g=g.numpy(), dx=dx.numpy(),
                                shard=np.array(Path(shard).name), base=np.array(base), bank=np.array(0),
                                table=np.array(dec.table), window=np.array(dec.window))
            manifest["cases"].append(name)

    json.dump(manifest, open(out / "MANIFEST.json", "w"), indent=1)
    print(f"{len(manifest['cases'])} cases -> {out}")


if __name__ == "__main__":
    main()
