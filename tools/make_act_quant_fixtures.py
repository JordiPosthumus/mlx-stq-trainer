"""Spec fixtures for exl3_mlx.act_quant (P1.3): run the spec's torch path (dsv41/act_quant.py, CPU) on
edge_case_values + random data (wide magnitudes, massive channels, exact 448*2^k / 6*2^k amax groups at the exponents
where Metal log2 is inexact) for fp32 and bf16 inputs; store inputs and outputs as raw bits.
  python tools/make_act_quant_fixtures.py --spec ~/experiments/dsv41-wide/dsv41 --out fixtures/act_quant"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


def load(spec_dir):
    p = Path(spec_dir).expanduser() / "act_quant.py"
    s = importlib.util.spec_from_file_location("spec_act_quant", p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m, hashlib.sha256(p.read_bytes()).hexdigest()


def inputs(aq, kind):
    block = aq.block_size(kind)
    g = torch.Generator().manual_seed(1031)
    parts = [aq.edge_case_values(kind)]
    for e in (-20, -8, 0, 4, 12, 18):
        parts.append(torch.randn(512, block, generator=g) * 2.0 ** e)
    heavy = torch.randn(256, block, generator=g)
    heavy[:, 3] *= 3e5  # massive-channel groups (real h has |x| ~ 3e5)
    parts.append(heavy)
    for k in (-31, -30, -27, -26, -15, -13, 0, 13, 15, 26, 27):  # amax exactly 448*2^k and 6*2^k
        for top in (448.0, 6.0):
            r = torch.randn(4, block, generator=g).clamp(-0.9, 0.9) * top * 2.0 ** k
            r[:, 0] = top * 2.0 ** k
            r[1, 0] = -top * 2.0 ** k
            parts.append(r)
    return torch.cat(parts).to(torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    aq, sha = load(a.spec)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"spec_file_sha256": sha, "cases": {}}
    for kind in aq.KINDS:
        x = inputs(aq, kind)
        for dt, tag, view in ((torch.float32, "fp32", torch.int32), (torch.bfloat16, "bf16", torch.int16)):
            xi = x.to(dt)
            y = aq._fake_quant_torch(xi, kind)
            name = f"{kind}_{tag}"
            np.save(out / f"{name}_in.npy", xi.view(view).numpy())
            np.save(out / f"{name}_out.npy", y.view(view).numpy())
            manifest["cases"][name] = {"shape": list(xi.shape), "out_sha256": hashlib.sha256(
                y.view(view).numpy().tobytes()).hexdigest()}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
