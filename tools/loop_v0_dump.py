"""V0 reference dump for sushi's looped decoder: the trainer's own entry op and LoRA site arithmetic on small random
inputs, on the CPU, written as one safetensors file that sushi's Zig tests compare against bit for bit.

    PYTHONPATH=src python tools/loop_v0_dump.py --out <sushi>/src/fixtures/dsv41_loop_ref.safetensors

Contents (S = row width: 1, 5 and 40, one per row path sushi takes: one row, a decode block, a wide chunk):
  entry.{gs,gm} [hc, D] f32, entry.{a} [2D, r], entry.{b} [r, D]    one entry (gates far from 0)
  entry.w<S>.{anchor,s} [S, hc, D] bf16, entry.w<S>.out              exl3_mlx.loop.entry_apply
  lora.{a} [in, r], lora.{b} [r, out] f32, lora.scale [1] f32        one LoRA pair
  lora.w<S>.{x} [S, in] bf16, .base [S, out] f32                     the site's input and its base projection in f32
  lora.w<S>.trainer, .sushi [S, out] bf16                             block.lora_apply under --lora-round trainer / sushi
  lora_g.{a} [G, in, r], lora_g.{b} [G, r, out]; lora_g.w<S>.{x} [G, S, in], .base [G, S, out]
  lora_g.w<S>.trainer [S, G * out]                                     the grouped wo_a site (block.A2's per-group concat)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exl3_mlx import block  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402

WIDTHS = (1, 5, 40)
HC, D, R = 4, 64, 8
IN, OUT, G = 64, 32, 2
SCALE = 2.0


class _Base:
    """block.STQ's interface over a given f32 base projection (the site arithmetic is all lora_apply adds)."""

    def __init__(self, base_f32):
        self.base = base_f32

    def f32(self, x):
        return self.base


def lora_site(base_f32, x, a, b, scale, mode):
    prev = block.LORA_ROUND[0]
    block.set_lora_round(mode)
    try:
        return block.lora_apply(_Base(base_f32), x, a, b, scale)
    finally:
        block.set_lora_round(prev)


def dump(seed=11):
    g = np.random.default_rng(seed)
    f32 = lambda *s, k=1.0: mx.array((k * g.standard_normal(s)).astype(np.float32))  # noqa: E731
    out = {}
    e = {"gs": f32(HC, D, k=0.7), "gm": f32(HC, D, k=0.5), "a": f32(2 * D, R, k=1 / np.sqrt(2 * D)),
         "b": f32(R, D, k=0.3)}
    for k, v in e.items():
        out[f"entry.{k}"] = v
    for S in WIDTHS:
        anchor = f32(S, HC, D, k=1.3).astype(mx.bfloat16)
        s = (f32(S, HC, D, k=0.8) + anchor.astype(mx.float32)).astype(mx.bfloat16)
        out[f"entry.w{S}.anchor"], out[f"entry.w{S}.s"] = anchor, s
        out[f"entry.w{S}.out"] = LP.entry_apply(anchor, s, e["gs"], e["gm"], e["a"], e["b"])
    a, b = f32(IN, R, k=1 / np.sqrt(IN)), f32(R, OUT, k=0.2)
    out["lora.a"], out["lora.b"], out["lora.scale"] = a, b, mx.array([SCALE], dtype=mx.float32)
    for S in WIDTHS:
        x = f32(S, IN).astype(mx.bfloat16)
        base = f32(S, OUT, k=0.6)
        out[f"lora.w{S}.x"], out[f"lora.w{S}.base"] = x, base
        for mode in block.LORA_ROUNDS:
            out[f"lora.w{S}.{mode}"] = lora_site(base, x, a, b, SCALE, mode)
    ga, gb = f32(G, IN, R, k=1 / np.sqrt(IN)), f32(G, R, OUT, k=0.2)
    out["lora_g.a"], out["lora_g.b"] = ga, gb
    for S in WIDTHS:
        x = f32(G, S, IN).astype(mx.bfloat16)
        base = f32(G, S, OUT, k=0.6)
        out[f"lora_g.w{S}.x"], out[f"lora_g.w{S}.base"] = x, base
        for mode in block.LORA_ROUNDS:  # block.A2: per group, then concatenated on the last axis
            out[f"lora_g.w{S}.{mode}"] = mx.concatenate(
                [lora_site(base[i], x[i], ga[i], gb[i], SCALE, mode) for i in range(G)], axis=-1)
    mx.eval(*out.values())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args(argv)
    with mx.stream(mx.cpu):
        out = dump(a.seed)
    mx.save_safetensors(a.out, {k: out[k] for k in sorted(out)})
    print(f"{a.out}: {len(out)} tensors")


if __name__ == "__main__":
    main()
