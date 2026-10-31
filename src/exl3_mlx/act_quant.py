"""Activation format round-trips (fp8 e4m3 g32, fp4 e2m1 g16 with e4m3 scale, fp4 e2m1 g32 with e8m0 scale), ported
from the spec (dsv41/act_quant.py at docs/SPEC_PIN): forward = exact format round trip in fp32, returned in the input
dtype; backward = identity (straight-through). ceil_log2 comes from the IEEE bits (exact; D4), never mx.log2 (Metal's
log2 is inexact at a few exact powers of two).

Known GPU divergence (pinned in tests/test_act_quant.py): Metal flushes subnormal fp32 inputs to zero, so for an input
element with 0 < |v| < 2^-126 the GPU result can differ from the spec in the sign of a zero, or (fp4_e8m0 only) by a
value of magnitude <= 2^-126. Normal and zero inputs are bitwise; the CPU stream is bitwise everywhere."""
from __future__ import annotations

import mlx.core as mx

KINDS = ("fp8", "fp4", "fp4_e8m0")
_E2M1_BOUNDARIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_CHUNK_GROUPS = 1 << 15


def block_size(kind: str) -> int:
    if kind not in KINDS:
        raise ValueError(f"Unknown activation quantization kind {kind!r}")
    return 16 if kind == "fp4" else 32


def pow2_exact(exponent):
    """2**exponent for integer-valued exponent, from the IEEE bits (exact)."""
    return ((exponent.astype(mx.int32) + 127) << 23).view(mx.float32)


def round_e4m3(x):
    """Nearest E4M3 value (saturating at 448, round-half-even)."""
    a = mx.minimum(mx.abs(x), 448.0)
    exponent = ((a.view(mx.int32) >> 23) & 255) - 127
    exponent = mx.maximum(exponent - 3, -9)
    return mx.sign(x) * mx.round(a * pow2_exact(-exponent)) * pow2_exact(exponent)


def ceil_log2_exact(v):
    bits = v.astype(mx.float32).view(mx.int32)
    exponent = ((bits >> 23) & 255) - 127
    return (exponent + ((bits & 0x7FFFFF) != 0).astype(mx.int32)).astype(mx.float32)


def quantize_blocks(v, kind: str):
    """v: fp32 [groups, block]; each row one scale group. Returns the dequantized fp32 values."""
    amax = mx.max(mx.abs(v), axis=-1, keepdims=True)
    if kind == "fp8":
        scale = pow2_exact(ceil_log2_exact(mx.maximum(amax, 1e-4) / 448.0))
        return round_e4m3(v / scale) * scale
    if kind == "fp4":
        scale = round_e4m3(mx.maximum(amax, 6 * 2**-9) / 6.0)
    else:
        scale = pow2_exact(ceil_log2_exact(mx.maximum(amax, 6 * 2**-126) / 6.0))
    z = mx.clip(v / scale, -6.0, 6.0)
    a = mx.abs(z)
    bounds = mx.array(_E2M1_BOUNDARIES, dtype=mx.float32)
    odd = (mx.arange(7) % 2) == 1
    idx = ((a[..., None] > bounds) | ((a[..., None] == bounds) & odd)).astype(mx.int32).sum(axis=-1)
    values = mx.array(_E2M1_VALUES, dtype=mx.float32)
    return mx.sign(z) * mx.take(values, idx) * scale


def fake_quant(x, kind: str):
    """The forward round trip only."""
    block = block_size(kind)
    if x.ndim < 1 or x.shape[-1] % block:
        raise ValueError(f"Activation feature dimension must be divisible by {block}")
    if x.size == 0:
        return x
    groups = mx.stop_gradient(x).reshape(-1, block)
    outs = [quantize_blocks(groups[s:s + _CHUNK_GROUPS].astype(mx.float32), kind).astype(x.dtype)
            for s in range(0, groups.shape[0], _CHUNK_GROUPS)]
    return (outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)).reshape(x.shape)


def quantize_activation(x, kind: str = "fp8"):
    """Exact format round trip forward, identity backward (straight-through)."""
    block_size(kind)

    @mx.custom_function
    def f(inp):
        return fake_quant(inp, kind)

    @f.vjp
    def f_vjp(primals, cotangent, output):
        return (cotangent,)

    return f(x)
