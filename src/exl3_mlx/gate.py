"""Router gate ported from the spec (dsv41/moe.py DeepSeekGate): sqrt-softplus scores, top-k on scores + bias
(selection only, no derivative; stable descending sort, LOW INDEX WINS TIES — PLAN R8 tie policy), route weights for a
fixed selection differentiable through the scores, normalised and scaled by route_scale.

`stable_topk_desc` is the single tie-policy primitive for discrete selections (router top-6, indexer top-512): a stable
argsort of the negated scores (MLX's argsort is stable on Metal and CPU; tests/test_gate.py pins it, including exact
ties straddling k)."""
from __future__ import annotations

import math

import mlx.core as mx


def stable_topk_desc(scores, k: int):
    """Indices of the k largest along the last axis; ties broken toward the lower index."""
    return mx.argsort(-scores, axis=-1)[..., :k]


class DeepSeekGate:
    def __init__(self, weight, bias, *, top_k=6, route_scale=1.5, gate_temp=1.0, norm_topk_prob=True):
        if weight.ndim != 2 or tuple(bias.shape) != (weight.shape[0],):
            raise ValueError("Router weight must be [experts, hidden], bias [experts]")
        if not 1 <= top_k <= weight.shape[0]:
            raise ValueError("top_k outside expert count")
        if gate_temp <= 0 or route_scale <= 0 or not math.isfinite(gate_temp + route_scale):
            raise ValueError("Routing scale and temperature must be positive and finite")
        self.weight, self.bias = mx.stop_gradient(weight), mx.stop_gradient(bias.astype(mx.float32))
        self.top_k, self.route_scale, self.gate_temp, self.norm_topk_prob = top_k, route_scale, gate_temp, norm_topk_prob

    def scores(self, x):
        logits = x.astype(mx.float32) @ self.weight.astype(mx.float32).T
        return mx.sqrt(mx.logaddexp(logits / self.gate_temp, mx.zeros((), dtype=mx.float32)))

    def select(self, scores):
        return stable_topk_desc(mx.stop_gradient(scores + self.bias), self.top_k)

    def combine(self, scores, indices):
        weights = mx.take_along_axis(scores, indices, axis=-1)
        if self.norm_topk_prob and self.top_k > 1:
            weights = weights / (mx.sum(weights, axis=-1, keepdims=True) + 1e-20)
        return weights * self.route_scale
