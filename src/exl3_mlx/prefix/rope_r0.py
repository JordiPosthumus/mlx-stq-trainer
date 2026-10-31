"""Rope R0 table for the prefix builder: float64 frequencies (incl. the YaRN `corrected` ramp for compressed layers)
and angles on the host, cos/sin in float64, rounded ONCE to fp32 — a port of the spec dsv41/attention.py
(_rope_key, _rope_table_f64, _cos_sin_f64). MLX has no GPU float64, so the table is built in numpy and uploaded.
Byte equality with the spec's torch table is a test (numpy and torch float64 transcendentals may differ by an ulp
before rounding): tests/prefix/test_rope_r0_spec.py."""
from __future__ import annotations

import math

import numpy as np


def rope_key(config, compressed: bool):
    d = config["qk_rope_head_dim"]
    if not compressed:
        return (d, float(config["rope_theta"]), None)
    r = config["rope_scaling"]
    return (d, float(config["compress_rope_theta"]),
            (r["original_max_position_embeddings"], r["beta_fast"], r["beta_slow"], r["factor"]))


def frequencies_f64(d, base, yarn) -> np.ndarray:
    freqs = 1.0 / (base ** (np.arange(0, d, 2, dtype=np.float64) / d))
    if yarn is not None:
        original, beta_fast, beta_slow, factor = yarn

        def corrected(rotations):
            return d * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))

        lo = max(math.floor(corrected(beta_fast)), 0)
        hi = min(math.ceil(corrected(beta_slow)), d - 1)
        ramp = np.clip((np.arange(d // 2, dtype=np.float64) - lo) / max(hi - lo, 1e-3), 0, 1)
        freqs = freqs * (1 - ramp) + freqs / factor * ramp
    return freqs


def cos_sin_table(config, n_positions: int, *, compressed: bool):
    """fp32 cos/sin [n_positions, d/2] for positions 0..n-1 (spec _cos_sin_f64 over torch.arange(n))."""
    key = rope_key(config, compressed)
    angles = np.arange(n_positions, dtype=np.float64)[:, None] * frequencies_f64(*key)[None, :]
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)
