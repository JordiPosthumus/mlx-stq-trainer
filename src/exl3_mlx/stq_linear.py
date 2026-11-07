"""Frozen STQ linear with the route-B backward, matching the spec (dsv41/exl3.py exl3_base / _FrozenEXL3):

  forward  y  = had128(had128(x * suh) @ M) * svh          (fp32 compute, cast to x.dtype)
  backward dx = had128(had128(g * svh) @ M^T) * suh        (no weight gradient: the base weight is frozen)

M is the decoded fp16 trellis (exact), widened to fp32 per pass. `stq_linear_packed` keeps only the packed trellis and
re-decodes in the backward (memory-light; what the trainer uses for streamed expert banks), `stq_linear` takes an
already-decoded M (for decode-once-per-step schedules that hold M for the duration of a visit).
"""
from __future__ import annotations

import mlx.core as mx

from .stq import StqDecode, decode, hadamard128


def _check(x, k, nout, suh, svh):
    if k % 128 or nout % 128:
        raise ValueError("STQ linear dimensions must be multiples of 128")
    if tuple(suh.shape) != (k,) or tuple(svh.shape) != (nout,):
        raise ValueError(f"expected suh[{k}] and svh[{nout}]")
    if x.shape[-1] != k:
        raise ValueError(f"expected input [..., {k}], got {tuple(x.shape)}")
    if x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise ValueError("input must be float16, bfloat16 or float32")


# b20fast instrumentation / precision experiment (both default None = the code path below is the original one):
#   PROBE: callable(tag, a, b) told the arrays that enter each GEMM (records dtypes/shapes only; never evaluates).
#   GEMM_DTYPE: mx.float16 / mx.bfloat16 -> the PRECISION VARIANT (NOT exact; never adopted): the GEMM inputs are cast to
#   that dtype (MLX accumulates in fp32 inside the kernel but rounds the GEMM OUTPUT to that dtype), Hadamard stays fp32.
PROBE = None
GEMM_DTYPE = None


def stq_base(x: mx.array, m: mx.array, suh: mx.array, svh: mx.array, *, transpose: bool = False) -> mx.array:
    """The spec's exl3_base with an already-decoded M [in, out] (any float dtype; computed in fp32)."""
    left, right = (svh, suh) if transpose else (suh, svh)
    xh = hadamard128(x.astype(mx.float32) * left.astype(mx.float32))
    if GEMM_DTYPE is not None:  # precision variant only
        w = m.astype(GEMM_DTYPE)
        a, b = xh.astype(GEMM_DTYPE), (w.T if transpose else w)
        if PROBE is not None:
            PROBE("stq", a, b)
        inner = (a @ b).astype(mx.float32)
        return (hadamard128(inner) * right.astype(mx.float32)).astype(x.dtype)
    w = m.astype(mx.float32)
    if PROBE is not None:
        PROBE("stq", xh, (w.T if transpose else w))
    inner = xh @ (w.T if transpose else w)
    return (hadamard128(inner) * right.astype(mx.float32)).astype(x.dtype)


def stq_linear(x: mx.array, m: mx.array, suh: mx.array, svh: mx.array) -> mx.array:
    """Frozen linear from a decoded M; gradient flows to x only (route B)."""
    _check(x, m.shape[0], m.shape[1], suh, svh)

    @mx.custom_function
    def f(inp):
        return stq_base(inp, m, suh, svh)

    @f.vjp
    def f_vjp(primals, cotangent, output):
        return (stq_base(cotangent, m, suh, svh, transpose=True),)

    return f(x)


def stq_linear_packed(x: mx.array, packed: mx.array, suh: mx.array, svh: mx.array, dec: StqDecode) -> mx.array:
    """Frozen linear that keeps only the packed trellis: decodes in the forward and again in the backward."""
    _check(x, packed.shape[0] * 16, packed.shape[1] * 16, suh, svh)

    @mx.custom_function
    def f(inp):
        return stq_base(inp, decode(packed, dec), suh, svh)

    @f.vjp
    def f_vjp(primals, cotangent, output):
        return (stq_base(cotangent, decode(packed, dec), suh, svh, transpose=True),)

    return f(x)
