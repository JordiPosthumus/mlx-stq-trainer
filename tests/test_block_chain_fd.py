"""N2 hardened chain test on the REAL layer (block.Layer, not the quarantined skeleton): the manual low-mem backward
vs central finite differences of Layer.forward, on real weights (layer 37), real routing (the real gate on real-scale
inputs, taped for the perturbed forwards as the spec's TapedMoE replays it), S = 640 (> the 512 top-k), several
random directions per tensor: every LoRA tensor of the layer AND the layer inputs h and pre (the window/sink paths
only reach the input gradient). fp32 policy with the activation quantizers as identity, so the forward is smooth
and FD agrees with the straight-through backward. Bar: rel err <= 1e-3 (README tolerance table, FD row).
Planted defects inside the backward (gate-path dx, the whole MoE dx, window-key grads, shared-expert dx, the
attention-output path) must each turn at least one check red.
Needs the real pack (KFORGE_PACK) and the parity refs (KFORGE_REFS, row C inputs); GPU; minutes. Run explicitly."""
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import block, stq
from exl3_mlx.block import Layer, LayerWeights

PACK = Path(os.environ.get("KFORGE_PACK", os.path.expanduser(
    "~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw")))
REFS = Path(os.environ.get("KFORGE_REFS", os.path.expanduser("~/kforge-parity/refs")))
S, LAYER, DIRS, BAR = 640, 37, 3, 1e-3


def load_setup():
    for f in (PACK / f"model-layer-{LAYER}.safetensors", REFS / "ref-default-C_S1024.safetensors"):
        if not f.exists():
            pytest.fail(f"{f} missing (a missing input is a failure, not a skip: R6)")
    cfg = json.loads((PACK / "config.json").read_text())["text_config"]
    W = LayerWeights(str(PACK), LAYER, cfg, stq.quant_from_config(str(PACK / "config.json"), "trunk_quant"),
                     stq.quant_from_config(str(PACK / "config.json"), "expert_quant"))
    R = mx.load(str(REFS / "ref-default-C_S1024.safetensors"))
    ad = mx.load(str(REFS / "adapter-default-init.safetensors"))
    f32 = lambda t: t.astype(mx.float32)
    h, pre = f32(R["L36.h_out"][0, :S]), f32(R["L36.pre_out"][0, :S])
    state = {"shared_kv": [f32(R["in.shared_kv"][0, :S])], "index_keys": [f32(R["in.index_keys"][0, :S])],
             "candidates": [R["in.candidates"][0, :S]], "selected": [R["L36.selected"][0, :S]]}
    # lora_b x 10: the refs' init B ~ N(0, 0.02^2) makes every LoRA-A directional derivative tiny next to the fp32
    # forward's rounding noise (FD sweep 2026-10-31: wo_b.a FD still noise-bound at a 0.3 x rms step). Any B works for a
    # gradient check; a larger one lifts the A signal out of the noise.
    lora = tuple(f32(ad[f"blocks.{LAYER}.attn.linears.{s_}.lora_{p_}"]) * (10.0 if p_ == "b" else 1.0)
                 for s_ in ("wq_a", "wo_b") for p_ in ("a", "b"))
    rng = np.random.default_rng(37)
    c_h = mx.array(rng.standard_normal(h.shape).astype(np.float32))
    c_p = mx.array(rng.standard_normal(pre.shape).astype(np.float32))
    return W, h, pre, state, lora, c_h, c_p, rng


@pytest.fixture(scope="module")
def setup():
    return load_setup()


def _identity_quant(monkeypatch):
    """Make the forward smooth for FD, consistently in forward and backward: activation quantizers -> identity, and
    no swiglu clamp (W.limit is patched per test; where(gate < limit) / clip(up) are kinks that FD steps cross: the
    sweep showed FD error growing LINEARLY with the step, the signature of kinks, not curvature)."""
    monkeypatch.setattr(block, "quantize_activation", lambda x, kind="fp8": x)


def _loss(W, h, pre, state, lora, c_h, c_p, taped):
    outs, nxt, _ = Layer(W, 2.0).forward([h], [pre], lora, state, select=False, taped_idx=taped)
    o, q = np.array(outs[0].astype(mx.float32), np.float64), np.array(nxt[0].astype(mx.float32), np.float64)
    return float((o * np.array(c_h, np.float64)).sum() + (q * np.array(c_p, np.float64)).sum())  # float64 on host


def _grads(W, h, pre, state, lora, c_h, c_p):
    layer = Layer(W, 2.0)
    outs, nxt, store = layer.forward([h], [pre], lora, state, select=False)
    dh, dpre, g = layer.backward([h], [pre], lora, state, store, [c_h], [c_p])
    return store, [dh[0], dpre[0], *g]


NAMES = ["h", "pre", "wq_a.a", "wq_a.b", "wo_b.a", "wo_b.b"]


LADDER = (1e-3, 3e-3, 1e-2, 3e-2)  # per-element step x rms


@pytest.fixture(scope="module")
def fd_table(setup):
    """FD directional derivatives on a step ladder (forward only: computed once, shared by the clean and defect
    checks). fp32 forward rounding gives the loss a fixed absolute noise (small steps noisy) and curvature biases large
    steps; the sweep (2026-10-31) put each tensor's best step at 3e-5..1e-3 error but at different steps, so each
    direction is checked at every rung and must agree at one of them (standard FD practice; defects err >= 4.5e-2)."""
    mp = pytest.MonkeyPatch()
    _identity_quant(mp)
    W, h, pre, state, lora, c_h, c_p, rng = setup
    mp.setattr(W, "limit", 0.0)
    store, grads = _grads(W, h, pre, state, lora, c_h, c_p)
    taped = store["idx"]
    prims = [h, pre, *lora]
    table = []
    for i, x in enumerate(prims):
        for _ in range(DIRS):
            d = mx.array(rng.standard_normal(x.shape).astype(np.float32))
            d = d / mx.sqrt((d * d).sum())
            rms = float(mx.sqrt((x * x).sum() / x.size).item())
            fds = []
            for rel in LADDER:
                eps = rel * rms * np.sqrt(x.size)
                def at(sign):
                    p = list(prims)
                    p[i] = x + sign * eps * d
                    return _loss(W, p[0], p[1], state, tuple(p[2:]), c_h, c_p, taped)
                fds.append((at(+1) - at(-1)) / (2 * eps))
            table.append((i, d, fds))
    mp.undo()
    return table, grads


def _check(table, grads):
    errs = {}
    for i, d, fds in table:
        an = float((grads[i].astype(mx.float32) * d).sum().item())
        # denominator: the directional value, floored at the TYPICAL random-direction magnitude |g|/sqrt(n). A random
        # direction nearly orthogonal to g has a tiny <g,d>, and a plain relative error then measures noise / ~0
        # (2026-10-31: the two failing directions had |<g,d>|/|g| = 1e-4, 3-34x below the random expectation, with
        # |an - fd| ~ 4e-7 |g|).
        gn = float(mx.sqrt((grads[i].astype(mx.float32) ** 2).sum()).item())
        den = max(abs(an), gn / np.sqrt(d.size), 1e-30)
        e = min(abs(an - fd) / den for fd in fds)
        errs.setdefault(NAMES[i], []).append(e)
        if e > BAR:
            print(f"  {NAMES[i]}: analytic {an:.6e} fd ladder {[f'{fd:.6e}' for fd in fds]} |g| {gn:.3e} "
                  f"(|<g,d>|/|g| = {abs(an) / gn:.2e}, random-direction expectation {1 / np.sqrt(d.size):.2e})")
    return {k: max(v) for k, v in errs.items()}


def test_manual_backward_matches_fd(setup, fd_table, monkeypatch):
    _identity_quant(monkeypatch)
    monkeypatch.setattr(setup[0], "limit", 0.0)
    table, grads = fd_table
    errs = _check(table, grads)
    print("max FD rel err per tensor:", {k: f"{v:.2e}" for k, v in errs.items()})
    assert all(v <= BAR for v in errs.values()), errs


DEFECTS = {
    "gate_dx_dropped": lambda mp: mp.setattr(block, "gate_weights",
                                             lambda W, xf, idx: mx.stop_gradient(W.gate.combine(W.gate.scores(xf), idx))),
    "moe_dx_dropped": lambda mp: mp.setattr(block, "F2", lambda m, h, p, c: block.hc_post(mx.stop_gradient(m), h, p, c)),
    "window_grad_zeroed": lambda mp: mp.setattr(block, "core_backward",
                                                lambda *a, **k: (lambda r: (r[0], r[1] * 0))(block.sparse_core_backward(*a, **k))),
    "shared_dx_dropped": lambda mp: mp.setattr(block, "shared_expert",
                                               lambda W, xf: mx.stop_gradient(block.swiglu_expert(xf, None, (W.w1, W.w3, W.w2), W.limit))),
    "attn_out_rope_frozen": lambda mp: mp.setattr(block, "rope", lambda x, c, start=0, compressed=True, inverse=False:
                                                  mx.stop_gradient(block.sparse_rope(x, c, start=start, compressed=compressed, inverse=inverse))
                                                  if inverse else block.sparse_rope(x, c, start=start, compressed=compressed)),
}


@pytest.mark.parametrize("defect", sorted(DEFECTS))
def test_planted_defect_goes_red(setup, fd_table, monkeypatch, defect):
    _identity_quant(monkeypatch)
    monkeypatch.setattr(setup[0], "limit", 0.0)
    block.sparse_core_backward, block.sparse_rope = block.core_backward, block.rope
    DEFECTS[defect](monkeypatch)
    W, h, pre, state, lora, c_h, c_p, _ = setup
    _, grads = _grads(W, h, pre, state, lora, c_h, c_p)
    errs = _check(fd_table[0], grads)
    print(defect, {k: f"{v:.2e}" for k, v in errs.items()})
    assert any(v > BAR for v in errs.values()), f"planted defect {defect} stayed green: {errs}"
