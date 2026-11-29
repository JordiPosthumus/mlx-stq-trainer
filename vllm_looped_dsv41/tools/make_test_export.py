#!/usr/bin/env python3
"""Test exports with a real export's layout: `identity` (gates and LoRA all zero: the loop must equal the plain model)
or `random` (seeded random gates / entry / LoRA large enough to move the logits). Writes loop.json with fresh sha256s.

  make_test_export.py <real export dir> <out dir> identity|random [--seed 0] [--hidden H --hc 4]
--hidden / --hc resize the entry for a model whose width differs from the real export (the LoRA shapes follow).
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("kind", choices=["identity", "random", "core_only"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    g = torch.Generator().manual_seed(a.seed)
    meta = json.loads((src / "loop.json").read_text())

    def fill(t, std, part):
        # core_only: entry and coda zero, core LoRA random -> depth 2 differs from depth 1 only if the core LoRA turns
        # on in pass >= 1 (the entry returns the anchor, so pass 1 would otherwise recompute pass 0 exactly)
        if a.kind == "identity" or (a.kind == "core_only" and part != "core"):
            return torch.zeros_like(t)
        return (torch.randn(t.shape, generator=g) * std).to(t.dtype)

    et = load_file(str(src / "entry.safetensors"))
    new = {}
    for k, t in et.items():
        std = {"gs": 0.8, "gm": 0.5, "a": 0.02, "b": 0.02}[k.rsplit(".", 1)[1]]
        new[k] = fill(t, std, "entry").contiguous()
    save_file(new, str(out / "entry.safetensors"))
    meta["entry_sha256"] = sha(out / "entry.safetensors")
    meta["zero_gates"] = {f"p{q}": a.kind != "random" for q in range(1, int(meta["passes"]))}
    for part in ("core", "coda"):
        if part not in meta.get("adapters", {}):
            continue
        (out / part).mkdir()
        t = load_file(str(src / part / "adapter.safetensors"))
        t = {k: fill(v, 0.05, part).contiguous() for k, v in t.items()}
        save_file(t, str(out / part / "adapter.safetensors"))
        s = sha(out / part / "adapter.safetensors")
        cfg = json.loads((src / part / "adapter_config.json").read_text())
        cfg["adapter_sha256"] = s
        (out / part / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        meta["adapters"][part]["adapter_sha256"] = s
    meta["source"] = {"test_export": a.kind, "seed": a.seed, "from": str(src)}
    (out / "loop.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{a.kind} export -> {out}")


if __name__ == "__main__":
    main()
