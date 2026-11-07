#!/usr/bin/env python3
"""Adapter variants for the B20 gates/ablations (PLAN_B20 s14.3, s14.6). From a trained B20 adapter dir:
  --mode site8      comp_wkv B zeroed (the 8-site adapter alone)
  --mode comp       every 8-site B zeroed (comp_wkv alone; wq_a/wo_b stay present with B = 0, i.e. unbound in sushi)
  --mode zero21_35  B zeroed on layers 21-35 (36-39 and comp_wkv kept)
  --mode nocomp     comp_wkv B zeroed (alias of site8, for the ablation naming)
  --mode scale16    alpha x16 (the LOG:1202 control for an ill-conditioned gate)
Writes <out>/adapter.safetensors + adapter_config.json (adapter_sha256 recomputed; "variant_of" + "variant" recorded).
Also: --strip-comp-init <init.safetensors> <out.safetensors>: an init without the comp_wkv pair (B20-39-Q launch)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
from exl3_mlx import stqtrain as T  # noqa: E402


def is_comp(k):
    return ".attn.compressor.wkv.lora_" in k


def layer_of(k):
    return int(k.split(".")[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter")
    ap.add_argument("--mode", choices=("site8", "comp", "zero21_35", "nocomp", "scale16"))
    ap.add_argument("--out")
    ap.add_argument("--strip-comp-init", nargs=2, metavar=("INIT", "OUT"))
    a = ap.parse_args()
    if a.strip_comp_init:
        src, dst = a.strip_comp_init
        t = T.load_tensors(src)
        kept = {k: v for k, v in t.items() if not is_comp(k)}
        if len(kept) == len(t):
            raise SystemExit(f"{src}: no comp_wkv pair to strip")
        if Path(dst).exists():
            raise SystemExit(f"{dst} exists")
        sha = T.save_tensors(kept, dst)
        print(json.dumps({"stripped": sorted(set(t) - set(kept)), "out": dst, "sha256": sha, "from_sha256": T.file_sha256(src)}))
        return
    src = Path(a.adapter)
    cfg = json.loads((src / "adapter_config.json").read_text())
    t = T.load_tensors(src / "adapter.safetensors")
    if T.file_sha256(src / "adapter.safetensors") != cfg["adapter_sha256"]:
        raise SystemExit("source adapter sha != its config")
    out = {}
    for k, v in t.items():
        v = np.array(v, np.float32)
        zero = False
        if k.endswith("lora_b"):
            if a.mode in ("site8", "nocomp") and is_comp(k):
                zero = True
            elif a.mode == "comp" and not is_comp(k):
                zero = True
            elif a.mode == "zero21_35" and not is_comp(k) and 21 <= layer_of(k) <= 35:
                zero = True
        out[k] = np.zeros_like(v) if zero else v
    dst = Path(a.out)
    dst.mkdir(parents=True, exist_ok=False)
    sha = T.save_tensors(out, dst / "adapter.safetensors")
    cfg2 = dict(cfg, adapter_sha256=sha, variant=a.mode, variant_of={"dir": str(src), "sha256": cfg["adapter_sha256"]})
    if a.mode == "scale16":
        cfg2["alpha"] = float(cfg["alpha"]) * 16
    (dst / "adapter_config.json").write_text(json.dumps(cfg2, indent=2) + "\n")
    nz = {k: float(np.abs(v).max()) for k, v in out.items() if k.endswith("lora_b")}
    print(json.dumps({"out": str(dst), "sha256": sha, "mode": a.mode,
                      "nonzero_B": sum(1 for x in nz.values() if x > 0), "zero_B": sum(1 for x in nz.values() if x == 0)}))


if __name__ == "__main__":
    main()
