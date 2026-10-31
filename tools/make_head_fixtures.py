"""Spec fixtures for exl3_mlx.suffix (P1.3): the dense bf16 head rows exactly as dsv41.stq_pack.StqArchive.head_rows
computes them (its loop body, with the spec's own decode_lut + dense_weight(exact=False), torch CPU; StqArchive itself
refuses the Studio's serving pack over a duplicate engram tensor, so the head trellis is read from model-globals) at three vocab ranges incl. the last partial chunk, and dsv41.suffix.chunked_nll forward
+ backward (bf16 hidden / weight, chunk 32, cotangent fp32(1/n) = the gradient of the per-token mean).
  python tools/make_head_fixtures.py --spec-root ~/experiments/dsv41-wide --pack <pack> --out fixtures/head"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

RANGES = ((0, 256), (64000, 64384), (129024, 129280))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-root", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.spec_root).expanduser()
    sys.path.insert(0, str(root))
    from dsv41 import stq as spec_stq
    from dsv41.suffix import chunked_nll
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = {"spec_sha256": {f: hashlib.sha256((root / "dsv41" / f).read_bytes()).hexdigest()
                           for f in ("stq_pack.py", "stq.py", "exl3.py", "suffix.py")}, "ranges": RANGES}
    pack = Path(a.pack).expanduser()
    gshard = str(pack / "model-globals.safetensors")
    trunk = spec_stq.StqDecode.from_block(json.loads((pack / "config.json").read_text())["trunk_quant"])
    _, k, nout, _ = spec_stq.stq_banks(gshard, "head")
    tr, su, sv = spec_stq.read_stq_linear(gshard, "head", 0)
    packed, suh, svh = tr, su, sv  # spec readers return torch tensors (int16, f16, f16), used as head_rows uses them

    def head_rows(a_, b_, chunk=8192):  # == StqArchive.head_rows loop body
        out_ = torch.empty((b_ - a_, k), dtype=torch.bfloat16)
        lo = a_ - a_ % 128
        while lo < b_:
            hi = min(lo + chunk, nout)
            m = spec_stq.decode_lut(packed[:, lo // 16:hi // 16].contiguous(), trunk)
            w = spec_stq.dense_weight(m, suh, svh[lo:hi], exact=False, transpose=True)
            s0, s1 = max(a_, lo), min(b_, hi)
            out_[s0 - a_:s1 - a_] = w[s0 - lo:s1 - lo].to(torch.bfloat16)
            lo = hi
        return out_

    rows = {f"rows_{lo}_{hi}": head_rows(lo, hi).view(torch.int16).numpy() for lo, hi in RANGES}
    np.savez(out / "head_rows.npz", **rows)
    g = torch.Generator().manual_seed(39)
    n, d, v = 70, 512, 4096
    hidden = (torch.randn(n, d, generator=g) * 2).to(torch.bfloat16).requires_grad_(True)
    weight = (torch.randn(v, d, generator=g) * 0.05).to(torch.bfloat16)
    targets = torch.randint(0, v, (n,), generator=g)
    nll = chunked_nll(hidden, weight, targets, chunk=32)
    (dh,) = torch.autograd.grad(nll / n, [hidden])
    np.savez(out / "nll.npz", hidden=hidden.detach().view(torch.int16).numpy(), weight=weight.view(torch.int16).numpy(),
             targets=targets.numpy(), nll=np.array(float(nll), np.float64), dhidden=dh.view(torch.int16).numpy())
    man["files"] = {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in ("head_rows.npz", "nll.npz")}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
