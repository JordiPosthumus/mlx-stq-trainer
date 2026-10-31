"""CPU-runnable smoke of the REAL block.Layer forward/backward (and stqtrain.Model.rows_grads plumbing) on tiny
synthetic weights: catches wiring bugs (tuple shapes, store keys, per-row paths) without a GPU host or the pack -
bc2e04b broke every real forward (a widened tuple unpacked to 4) while all fake-model tests stayed green.
Checks: forward runs; keep_ffn_side=True and False give bitwise-identical outputs and grads; per_row grads sum to the
summed grads; a 2-row layer-major pass gives each row the same grads as its one-row pass."""
import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import block
from exl3_mlx.block import STQ, Layer
from exl3_mlx.gate import DeepSeekGate
from exl3_mlx.hc import HyperConnection

D, QL, H, HD, OG, INTER, NEXP, TOPK, S = 256, 128, 2, 128, 2, 128, 4, 2, 48
CFG = {"rms_norm_eps": 1e-6, "num_attention_heads": H, "head_dim": HD, "qk_rope_head_dim": 64, "rope_theta": 10000,
       "compress_rope_theta": 160000, "rope_scaling": {"factor": 16, "beta_fast": 32, "beta_slow": 1,
       "original_max_position_embeddings": 65536}, "o_groups": OG, "sliding_window": 16, "n_routed_experts": NEXP,
       "num_experts_per_tok": TOPK, "routed_scaling_factor": 1.5, "hc_mult": 4, "hc_sinkhorn_iters": 20,
       "hc_eps": 1e-6, "swiglu_limit": 10.0}


def _stq(g, din, dout):
    return STQ(mx.array((g.standard_normal((din, dout)) * 0.05).astype(np.float16)),
               mx.array((1 + 0.1 * g.standard_normal(din)).astype(np.float32)),
               mx.array((1 + 0.1 * g.standard_normal(dout)).astype(np.float32)))


class SynthW:
    def __init__(self, seed=0):
        g = np.random.default_rng(seed)
        self.config, self.layer, self.index_source, self.limit = CFG, 37, False, 10.0
        self.wq_a, self.wq_b, self.wkv = _stq(g, D, QL), _stq(g, QL, H * HD), _stq(g, D, HD)
        self.wo_a = [_stq(g, H * HD // OG, 128) for _ in range(OG)]
        self.wo_b = _stq(g, 128 * OG, D)
        self.w1, self.w3, self.w2 = _stq(g, D, INTER), _stq(g, D, INTER), _stq(g, INTER, D)
        f = lambda *s: mx.array(g.standard_normal(s).astype(np.float32))
        self.gate = DeepSeekGate(f(NEXP, D).astype(mx.bfloat16) * 0.05, f(NEXP) * 0.01, top_k=TOPK, route_scale=1.5)
        self.q_norm, self.kv_norm = mx.ones(QL), mx.ones(HD)
        self.attn_norm, self.ffn_norm, self.sink = mx.ones(D), mx.ones(D), f(H)
        mixes = (2 + 4) * 4
        self.hc_attn = HyperConnection(f(mixes, 4 * D) * 0.01, mx.array([1.0, 1.0, 1.0]), f(mixes) * 0.1)
        self.hc_ffn = HyperConnection(f(mixes, 4 * D) * 0.01, mx.array([1.0, 1.0, 1.0]), f(mixes) * 0.1)
        self._experts = [[_stq(g, D, INTER), _stq(g, D, INTER), _stq(g, INTER, D)] for _ in range(NEXP)]

    def expert(self, e):
        return self._experts[e]


def _inputs(seed, s=S):
    g = np.random.default_rng(seed)
    h = mx.array(g.standard_normal((s, 4, D)).astype(np.float32)).astype(mx.bfloat16)
    pre = mx.array((0.5 + 0.1 * g.random((s, 4))).astype(np.float32))
    st = {"shared_kv": [mx.array(g.standard_normal((s, HD)).astype(np.float32)).astype(mx.bfloat16)],
          "index_keys": [mx.zeros((s, 128), dtype=mx.bfloat16)], "candidates": [mx.zeros((s, 1), dtype=mx.uint8)],
          "selected": [mx.array(np.tile(np.arange(4, dtype=np.int32), (s, 1)))]}
    cot = mx.array(g.standard_normal((s, 4, D)).astype(np.float32)).astype(mx.bfloat16)
    cp = mx.array(g.standard_normal((s, 4)).astype(np.float32))
    return h, pre, st, cot, cp


def _lora(W, r=4, seed=1):
    g = np.random.default_rng(seed)
    m = lambda a, b: mx.array((0.05 * g.standard_normal((a, b))).astype(np.float32))
    d = {k: (m(getattr(W, k).m.shape[0], r), m(r, getattr(W, k).m.shape[1]))
         for k in ("wq_a", "wq_b", "wkv", "wo_b", "w1", "w3", "w2")}
    d["wo_a"] = (mx.array((0.05 * g.standard_normal((OG, 128, r))).astype(np.float32)),
                 mx.array((0.05 * g.standard_normal((OG, r, 128))).astype(np.float32)))
    return d


def _run(W, lora, keep, rows, keep_attn=False):
    layer = Layer(W, 2.0, keep_ffn_side=keep, keep_attn_side=keep_attn)
    hs, pres = [x[0] for x in rows], [x[1] for x in rows]
    state = {k: [x[2][k][0] for x in rows] for k in rows[0][2]}
    outs, nxt, store = layer.forward(hs, pres, lora, state, select=False)
    dh, dp, g = layer.backward(hs, pres, lora, state, store, [x[3] for x in rows], [x[4] for x in rows], per_row=True)
    mx.eval(outs, nxt, dh, dp, g)
    return outs, nxt, dh, dp, g


def _eq(a, b):
    return all(mx.array_equal(x, y) for x, y in zip(a, b))


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def test_forward_backward_runs_and_keep_equals_recompute():
    W = SynthW()
    lora = _lora(W)
    rows = [_inputs(3)]
    o1, n1, dh1, dp1, g1 = _run(W, lora, True, rows)
    o2, n2, dh2, dp2, g2 = _run(W, lora, False, rows)
    assert _eq(o1, o2) and _eq(n1, n2) and _eq(dh1, dh2) and _eq(dp1, dp2)
    for k in g1[0]:
        assert _eq(g1[0][k], g2[0][k]), k


def test_two_row_pass_equals_one_row_passes():
    W = SynthW()
    lora = _lora(W)
    r1, r2 = _inputs(5), _inputs(6, s=40)
    _, _, _, _, gb = _run(W, lora, True, [r1, r2])
    _, _, _, _, ga = _run(W, lora, True, [r1])
    _, _, _, _, gc = _run(W, lora, True, [r2])
    for k in ga[0]:
        assert _eq(gb[0][k], ga[0][k]) and _eq(gb[1][k], gc[0][k]), k


def test_per_row_sums_to_summed():
    W = SynthW()
    lora = _lora(W)
    rows = [_inputs(7), _inputs(8)]
    _, _, _, _, per = _run(W, lora, True, rows)
    layer = Layer(W, 2.0)
    hs, pres = [x[0] for x in rows], [x[1] for x in rows]
    state = {k: [x[2][k][0] for x in rows] for k in rows[0][2]}
    _, _, store = layer.forward(hs, pres, lora, state, select=False)
    _, _, summed = layer.backward(hs, pres, lora, state, store, [x[3] for x in rows], [x[4] for x in rows])
    for k in summed:
        for i in range(2):
            want = per[0][k][i] + per[1][k][i]
            assert mx.allclose(summed[k][i], want, rtol=1e-6, atol=1e-7), k


def test_keep_attn_side_equals_recompute():
    W = SynthW()
    lora = _lora(W)
    rows = [_inputs(9)]
    a = _run(W, lora, True, rows, keep_attn=True)
    b = _run(W, lora, False, rows, keep_attn=False)
    assert _eq(a[0], b[0]) and _eq(a[2], b[2]) and _eq(a[3], b[3])
    for k in a[4][0]:
        assert _eq(a[4][0][k], b[4][0][k]), k
