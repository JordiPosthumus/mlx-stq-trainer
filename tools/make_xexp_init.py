"""Draw the c1 xexp init (PLAN_C1 v2 item 2): stqtrain.init_lora - the SAME scheme and generator as r0-main-init
(numpy PCG64(seed); A ~ U(-1/sqrt(in), 1/sqrt(in)), B = 0) - over sites ("xexp",) for the selected experts, with the
expert projection dims read from the pack's safetensors headers (suh = input dim, svh = output dim of each rate group),
so no expert is decoded and no GPU is needed. Writes the init + its .json sidecar (the driver checks seed / rank there)
and prints per-site ||A||_F next to a reference init's (arm A's r0-main-init) when given.
  python tools/make_xexp_init.py --pack PACK --select SEL.json --out INIT.safetensors [--seed 1031 --rank 16]
                                 [--compare-init r0-main-init.safetensors]"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
import mlx.core as mx  # noqa: E402

mx.set_default_device(mx.cpu)
from exl3_mlx import block, stq  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402

PROJ = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}


class _M:
    def __init__(self, din, dout):
        self.m = np.empty((din, dout), dtype=np.float32)  # shape only (np.empty: no memory touched)


class HeaderW:
    """Duck-types LayerWeights.expert(e) for init_lora: (w1, w3, w2) objects whose .m.shape = (in, out)."""

    def __init__(self, pack, layer):
        self.path = f"{pack}/model-layer-{layer}.safetensors"
        if not Path(self.path).exists():
            self.path = f"{pack}/model-layer-{layer:02d}.safetensors"
        self.layer = layer
        self.sizes = stq.layer_group_sizes(self.path, layer)
        _, self.h = stq.st_header(self.path)

    def expert(self, e):
        g, _ = stq.expert_bank(self.sizes, e)
        out = []
        for p in block.XPROJ:
            base = f"model.layers.{self.layer}.mlp.switch_mlp.{PROJ[p]}.g{g}"
            out.append(_M(self.h[base + ".suh"]["shape"][1], self.h[base + ".svh"]["shape"][1]))
        return out


def site_norms(tensors):
    acc = {}
    for k, v in tensors.items():
        if not k.endswith("lora_a"):
            continue
        p = k.split(".")
        site = p[5] if len(p) == 7 and p[3] == "experts" else p[-2]
        acc[site] = acc.get(site, 0.0) + float(np.sum(np.asarray(v, np.float64) ** 2))
    return {s: float(np.sqrt(v)) for s, v in sorted(acc.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--select", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1031)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--compare-init", default=None)
    a = ap.parse_args()
    sel = {int(L): [int(e) for e in v] for L, v in json.loads(Path(a.select).read_text()).items()}
    layers = tuple(sorted(sel))
    weights = {L: HeaderW(a.pack, L) for L in layers}
    lora = T.init_lora(weights, layers, (block.XEXP,), a.rank, a.seed, experts=sel)
    tens = T.lora_to_tensors(lora)
    if any(float(np.abs(v).max()) != 0.0 for k, v in tens.items() if k.endswith("lora_b")):
        raise SystemExit("B must be exactly 0")
    sha = T.save_tensors(tens, a.out)
    rec = {"seed": a.seed, "rank": a.rank, "sites": [block.XEXP], "sha256": sha, "drawn_by": "stqtrain.init_lora",
           "dims_from": "pack safetensors headers (suh/svh)", "experts_select_sha256":
           hashlib.sha256(Path(a.select).read_bytes()).hexdigest(), "n_params": int(sum(v.size for v in tens.values())),
           "a_fro_by_site": site_norms(tens)}
    if a.compare_init:
        rec["compare_init"] = {"path": a.compare_init, "sha256": T.file_sha256(a.compare_init),
                               "a_fro_by_site": site_norms(T.load_tensors(a.compare_init))}
    Path(str(a.out) + ".json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))


if __name__ == "__main__":
    main()
