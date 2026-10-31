"""Rope ported from the spec (dsv41/attention.py rope / rope_cos_sin / _rope_table_f64 at docs/SPEC_PIN, D17).

cos/sin come from a float64 host table (float64 frequencies incl. the YaRN `corrected` ramp for the compressed regime,
angle = pos * f in float64, cos/sin in float64) rounded ONCE to fp32. Only the pair rotation runs in fp32 (GPT-J
interleaved pairs on the last qk_rope_head_dim features); the result is cast back to x.dtype. Layers with
compress_ratio > 0 (2..39) use compress_rope_theta + the YaRN ramp; ratio-0 layers use rope_theta.
"""
from __future__ import annotations

import math
from functools import lru_cache

import mlx.core as mx
import numpy as np


def rope_key(config, compressed: bool):
    d = config["qk_rope_head_dim"]
    if not compressed:
        return (d, float(config["rope_theta"]), None)
    r = config["rope_scaling"]
    return (d, float(config["compress_rope_theta"]),
            (r["original_max_position_embeddings"], r["beta_fast"], r["beta_slow"], r["factor"]))


def rope_table_f64(d, base, yarn):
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


@lru_cache(maxsize=16)
def _cos_sin(key, n):
    angles = np.arange(n, dtype=np.float64)[:, None] * rope_table_f64(*key)[None, :]
    return mx.array(np.cos(angles).astype(np.float32)), mx.array(np.sin(angles).astype(np.float32))


def rope_cos_sin(config, positions_start: int, length: int, *, compressed: bool):
    """fp32 cos/sin [length, d/2] for positions start..start+length-1 (nonnegative)."""
    if positions_start < 0:
        raise ValueError("rope positions must be nonnegative")
    key = rope_key(config, compressed)
    n = 1 << max(12, (positions_start + length - 1).bit_length())
    c, s = _cos_sin(key, n)
    return c[positions_start:positions_start + length], s[positions_start:positions_start + length]


def rope(x, config, *, start: int = 0, compressed: bool, inverse: bool = False):
    """x [S, ..., D] with positions start..start+S-1 along axis 0; rotates interleaved pairs of the last d dims."""
    d = config["qk_rope_head_dim"]
    c, s = rope_cos_sin(config, start, x.shape[0], compressed=compressed)
    if inverse:
        s = -s
    shape = (x.shape[0],) + (1,) * (x.ndim - 2) + (d // 2,)
    c, s = c.reshape(shape), s.reshape(shape)
    tail = x[..., -d:].astype(mx.float32)
    a, b = tail[..., ::2], tail[..., 1::2]
    rotated = mx.stack([a * c - b * s, a * s + b * c], axis=-1).reshape(tail.shape)
    return mx.concatenate([x[..., :-d], rotated.astype(x.dtype)], axis=-1)
