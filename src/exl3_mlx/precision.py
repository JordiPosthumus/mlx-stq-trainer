"""Tier A precision guard (PLAN v2 §5).

On M5-family GPUs, MLX 0.32.4's NAX matmul kernels compute fp32 GEMMs at reduced precision (max rel err ~9e-4 vs
float64 on a 512x2048 @ 2048x1024 product, against ~1e-6 on M1/M4 or on the CPU). Tier A parity needs full fp32, which
MLX selects when the GPU architecture is overridden to a pre-NAX family: MLX_METAL_GPU_ARCH=applegpu_g16s. Training
jobs call require_tier_a() at startup; a Tier B (fast, NAX) mode must be chosen explicitly and validated separately.
"""
from __future__ import annotations

import os

import mlx.core as mx
import numpy as np

TIER_A_ARCH = "applegpu_g16s"
TIER_A_MAX_REL = 1e-5


def fp32_matmul_rel_err(seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((512, 2048)).astype(np.float32)
    b = rng.standard_normal((2048, 1024)).astype(np.float32)
    ref = a.astype(np.float64) @ b.astype(np.float64)
    c = mx.array(a) @ mx.array(b)
    mx.eval(c)
    return float(np.abs(np.array(c, dtype=np.float64) - ref).max() / np.abs(ref).max())


def require_tier_a() -> dict:
    """Raise unless the default device computes fp32 matmuls at Tier A precision; return the evidence."""
    err = fp32_matmul_rel_err()
    info = {"fp32_matmul_rel_err": err, "arch": mx.device_info().get("architecture"),
            "MLX_METAL_GPU_ARCH": os.environ.get("MLX_METAL_GPU_ARCH")}
    if err > TIER_A_MAX_REL:
        raise RuntimeError(f"fp32 matmul rel err {err:.2e} > {TIER_A_MAX_REL:.0e} on {info['arch']}: Tier A needs "
                           f"MLX_METAL_GPU_ARCH={TIER_A_ARCH} on M5-family GPUs ({info})")
    return info
