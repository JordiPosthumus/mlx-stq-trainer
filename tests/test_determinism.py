"""P1.6 determinism: the sparse-core window gradient (the only colliding scatter in the trainer's backward) must be
bitwise run-to-run reproducible and equal (to fp32 rounding) the spec-shaped scatter-add; the band construction must
equal the scatter exactly in float64-like conditions (integer-valued inputs)."""
import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx.sparse import core_backward


def _inputs(s, h=4, d=64, c=24, k=8, seed=0):
    rng = np.random.default_rng(seed)
    q = mx.array(rng.standard_normal((s, h, d)).astype(np.float32)).astype(mx.bfloat16)
    win = mx.array(rng.standard_normal((s, d)).astype(np.float32)).astype(mx.bfloat16)
    comp = mx.array(rng.standard_normal((c, d)).astype(np.float32)).astype(mx.bfloat16)
    sel = np.sort(rng.integers(-1, c, (s, k)), axis=-1).astype(np.int32)
    cot = mx.array(rng.standard_normal((s, h, d)).astype(np.float32)).astype(mx.bfloat16)
    sink = mx.array(rng.standard_normal(h).astype(np.float32))
    return cot, q, win, comp, mx.array(sel), sink


@pytest.mark.parametrize("s,ws,qc", [(300, 128, 16), (77, 32, 16), (50, 128, 16), (200, 64, 32), (33, 8, 4)])
def test_band_equals_scatter(s, ws, qc):
    args = _inputs(s)
    dq_d, dw_d = core_backward(*args, ws, qc, deterministic=True)
    dq_s, dw_s = core_backward(*args, ws, qc, deterministic=False)
    assert mx.array_equal(dq_d, dq_s)
    a, b = np.array(dw_d.astype(mx.float32), np.float64), np.array(dw_s.astype(mx.float32), np.float64)
    assert np.linalg.norm(a - b) / np.linalg.norm(b) < 2e-3  # bf16 output, fp32 sums in a different order
    assert (a == b).mean() > 0.98


def test_band_exact_on_integer_values():
    """With small-integer dk the fp32 sums are exact in any order, so band == scatter bitwise (pins the indexing)."""
    from exl3_mlx.sparse import _overlap_add, _scatter_add, _window_local, window_indices
    rng = np.random.default_rng(3)
    s, width, qc, d = 70, 16, 8, 8
    span = -(-(qc + width - 1) // qc) * qc
    acc = mx.zeros((s, d), dtype=mx.float32)
    bands = []
    for start in range(0, s, qc):
        cnt = min(qc, s - start)
        dk = mx.array(rng.integers(-8, 9, (cnt, width, d)).astype(np.float32))
        wi = window_indices(start, cnt, s, width)
        acc = _scatter_add(acc, wi, dk)
        bands.append(_window_local(dk, start, width, span))
    assert mx.array_equal(_overlap_add(bands, qc, width, s), acc)


def test_window_grad_bitwise_repeatable():
    args = _inputs(1500, h=8, d=128, c=200, k=32, seed=1)
    runs = [core_backward(*args, 128, 16, deterministic=True)[1] for _ in range(3)]
    for r in runs[1:]:
        assert mx.array_equal(r.view(mx.int16), runs[0].view(mx.int16))
