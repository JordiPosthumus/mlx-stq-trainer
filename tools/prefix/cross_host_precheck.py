"""Cross-host byte-equality pre-check for the dsv41-cpu producer (coordinator 15:25; review F6): run the SPEC on
CPU for one row (R1, group 1, per-sequence) over layers 0..K on THIS host and compare the resulting state with a
reference dump from the reference host (the mini's M1c run: R1_in_L{K+1:02d}.safetensors = the per-sequence state
after layer K). Byte-identical h/pre/kv0..kv3 => this host may join the single producer class (confirm later with
a full-row comparison); any difference => a separate producer (never mixed into the same run).

  python cross_host_precheck.py --spec SPEC --prefix-src SRC --root VIEW --rows m1_rows.npz --sidecar sidecar_R1.npz \
      --ref R1_in_L03.safetensors --last-layer 2 --threads 6 --out result.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--prefix-src", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--sidecar", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--last-layer", type=int, default=2)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.path.expanduser(a.spec))
    sys.path.insert(0, os.path.expanduser(a.prefix_src))
    import torch
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    from safetensors.torch import load_file
    from dsv41 import prefix_cuda as pc, prefix_stq
    from dsv41.engram import dequant_rows
    from exl3_mlx.prefix import engram_rows as er

    root = Path(os.path.expanduser(a.root))
    config = json.loads((root / "config.json").read_text())["text_config"]
    manifest = json.loads((root / "engram" / "engram-manifest.json").read_text())
    token_map = er.load_token_map(root, config)
    layout = er.layout_from_manifest(config, manifest)
    msha = hashlib.sha256((root / "engram" / "engram-manifest.json").read_bytes()).hexdigest()
    R1 = np.load(os.path.expanduser(a.rows))["R1"].reshape(-1).astype(np.int64)
    side = er.SidecarRows(os.path.expanduser(a.sidecar), R1, token_map, config, layout, msha)
    hashes = er.hash_ids(R1.reshape(1, -1), token_map, config, layout)

    def gather(layer):
        ids = hashes[:, :, config["engram_layer_ids"].index(layer)]
        unique, inverse = np.unique(ids, return_inverse=True)
        value = dequant_rows(side.read_rows(layer, unique), torch.bfloat16)
        return value[torch.from_numpy(inverse.reshape(-1).astype(np.int64))].reshape(*ids.shape, 256)

    prefix_stq._sp.install()
    prod = prefix_stq.StqPrefixProducer(root, boundary=36, device="cpu")
    t0 = time.monotonic()
    states = [prod.initial_state(R1)]
    for i in range(a.last_layer + 1):
        block = prod.build_layer(i)
        eng = [gather(i)] if i in config["engram_layer_ids"] else None
        states = pc.layer_major_step(block, states, eng, device="cpu", state_device="cpu", bank=prod.bank,
                                     depth=prod.depth, consume=True, batched=False)
        del block
        prod.bank.discard()
    dt = time.monotonic() - t0
    h, pre, kv = states[0]
    ref = load_file(os.path.expanduser(a.ref))
    mine = {"h": h, "pre": pre, "kv0": kv[0], "kv1": kv[1], "kv2": kv[2], "kv3": kv[3]}
    res = {"host": platform.node(), "machine": platform.machine(), "macos": platform.mac_ver()[0],
           "torch": torch.__version__, "threads": a.threads, "last_layer": a.last_layer, "seconds": round(dt, 1),
           "tensors": {}}
    for k, v in mine.items():
        r = ref[k]
        same = tuple(v.shape) == tuple(r.shape) and torch.equal(v.contiguous().view(-1).view(torch.uint8),
                                                                r.contiguous().view(-1).view(torch.uint8))
        entry = {"identical": bool(same), "shape": list(v.shape),
                 "sha256": hashlib.sha256(v.contiguous().view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
        if not same and v.shape == r.shape and v.numel():
            entry["frac_diff"] = float((v.contiguous().view(-1).view(torch.uint8) !=
                                        r.contiguous().view(-1).view(torch.uint8)).float().mean())
        res["tensors"][k] = entry
    res["identical"] = all(t["identical"] for t in res["tensors"].values())
    Path(os.path.expanduser(a.out)).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
