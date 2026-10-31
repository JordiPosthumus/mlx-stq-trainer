"""R8 tie policy: stable descending top-k, low index wins exact ties (router top-6, indexer top-512)."""
import mlx.core as mx
import numpy as np

from exl3_mlx.gate import DeepSeekGate, stable_topk_desc


def test_exact_ties_straddling_k_pick_low_index():
    s = mx.array([[1.0, 5.0, 3.0, 5.0, 3.0, 3.0, 0.5]])
    # top-4: 5 (idx 1), 5 (idx 3), then the 3s at idx 2, 4 (idx 5 loses the tie at the boundary)
    assert stable_topk_desc(s, 4).tolist() == [[1, 3, 2, 4]]


def test_indexer_sized_ties_at_the_512_boundary():
    rng = np.random.default_rng(0)
    v = rng.standard_normal(2000).astype(np.float32)
    v[100:700] = 7.0  # 600 exact ties straddling k = 512
    top = np.array(stable_topk_desc(mx.array(v[None]), 512))[0]
    assert sorted(top.tolist()) == list(range(100, 612))


def test_planted_wrong_policy_is_detected():
    s = mx.array([[2.0, 2.0, 2.0, 1.0]])
    high_first = list(np.argsort(-np.array(s)[0], kind="stable")[::-1][:2])  # a wrong (high-index) tie policy
    assert stable_topk_desc(s, 2).tolist()[0] != high_first


def test_gate_select_and_combine_match_formula():
    rng = np.random.default_rng(1)
    w = mx.array(rng.standard_normal((16, 32)).astype(np.float32))
    b = mx.array(rng.standard_normal(16).astype(np.float32) * 0.1)
    g = DeepSeekGate(w, b, top_k=4, route_scale=1.5)
    x = mx.array(rng.standard_normal((5, 32)).astype(np.float32))
    sc = g.scores(x)
    idx = g.select(sc)
    wts = g.combine(sc, idx)
    logits = np.asarray(x) @ np.asarray(w).T
    ref_sc = np.sqrt(np.logaddexp(logits, 0))
    ref_idx = np.argsort(-(ref_sc + np.asarray(b)), axis=-1, kind="stable")[:, :4]
    assert np.array_equal(np.asarray(idx), ref_idx)
    ref_w = np.take_along_axis(ref_sc, ref_idx, -1)
    ref_w = ref_w / (ref_w.sum(-1, keepdims=True) + 1e-20) * 1.5
    assert np.allclose(np.asarray(wts), ref_w, rtol=1e-5, atol=1e-6)
