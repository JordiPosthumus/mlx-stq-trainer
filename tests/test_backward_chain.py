"""R3: the hand-built segment-VJP backward (bench/quarantine/step_skeleton.LayerRun.backward) equals mx.vjp of the
composed layer, per tensor, and agrees with finite differences on the LoRA parameters. Real layer-36 weights (trunk +
6 routed experts; the taped routing is pinned to experts 0..5 so only 6 are decoded), small S, fp32 policy.
Also checks the two spike bugs are gone: a planted copy of the old ffn_post VJP (routed output zeroed) must fail.

Needs the pack (KFORGE_PACK, default the Studio's) — GPU test; run under the host gpu-lock (tools/gpu_test.sh)."""
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "bench"))
sys.path.insert(0, str(TREE / "bench" / "quarantine"))
PACK = Path(os.environ.get("KFORGE_PACK", os.path.expanduser(
    "~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw")))

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def setup():
    if not (PACK / "model-trunk-36.safetensors").exists():
        pytest.fail(f"pack not found at {PACK} (set KFORGE_PACK)")
    import step_skeleton as K
    from exl3_mlx import stq
    K.SD = mx.float32
    dec_t = stq.quant_from_config(str(PACK / "config.json"), "trunk_quant")
    dec_e = stq.quant_from_config(str(PACK / "config.json"), "expert_quant")
    tr = K.Trunk(str(PACK / "model-trunk-36.safetensors"), dec_t, 36)
    banks = K.Banks(str(PACK / "model-layer-36.safetensors"), dec_e, 36)
    rng = np.random.default_rng(3)
    S, R = 40, 2
    rows = []
    for r in range(R):
        h = rng.standard_normal((S, 4, 5120)).astype(np.float32) * np.array([0.6, 0.8, 1.0, 1.2])[None, :, None]
        h[:, :, [11, 900]] *= 20.0
        pre = (rng.random((S, 4)).astype(np.float32) * 0.5 + 0.25)
        rows.append((mx.array(h), mx.array(pre), mx.array(rng.standard_normal((S, 512)).astype(np.float32)),
                     mx.array(rng.standard_normal((S, 128)).astype(np.float32))))
    ad = [mx.array(rng.standard_normal(sh).astype(np.float32) * 0.02)
          for sh in ((16, 5120), (1280, 16), (16, 8192), (5120, 16))]
    idx = [mx.broadcast_to(mx.arange(6, dtype=mx.uint32)[None], (S, 6)) for _ in range(R)]
    hs, pres, comps = [r[0] for r in rows], [r[1] for r in rows], [mx.stop_gradient(r[2]) for r in rows]
    sels = [K.indexer_select(hs[i], pres[i], ad[0], ad[1], tr, 2.0, rows[i][3]) for i in range(R)]
    run = K.LayerRun(tr, banks, comps, sels, 2.0, 16)
    cots = [mx.array(rng.standard_normal((S, 4, 5120)).astype(np.float32) * 1e-2) for _ in range(R)]
    cpre = [mx.array(rng.standard_normal((S, 4)).astype(np.float32) * 1e-2) for _ in range(R)]
    return K, tr, banks, run, hs, pres, comps, sels, ad, idx, cots, cpre


def composed(K, tr, banks, comps, sels, idx, hs, pres, ad, scale=2.0):
    """The whole layer for all rows as ONE differentiable function (no manual pieces)."""
    slots = [K.expert_slots(np.array(i)) for i in idx]
    experts = {k: banks.decoded(k) for k in range(6)}
    outs, fpres = [], []
    for r in range(len(hs)):
        q, kv, attn_pre, post, comb = K.A1(hs[r], pres[r], ad[0], ad[1], tr, scale)
        o = mx.concatenate([K._core_chunk(q[i:i + 16], kv, comps[r], sels[r][i:i + 16], tr.sink, i)
                            for i in range(0, q.shape[0], 16)], axis=0)
        h_mid = K.A2(o, hs[r], post, comb, ad[2], ad[3], tr, scale)
        xf, ffn_pre, post2, comb2, w = K.F1(h_mid, attn_pre, idx[r], tr)
        routed = mx.zeros((xf.shape[0], 5120), dtype=mx.float32)
        for k, (tok, slot) in enumerate(slots[r][:6]):
            if len(tok):
                ti = mx.array(tok.astype(np.int32))
                wk = w[ti, mx.array(slot.astype(np.int32))]
                routed = routed.at[ti].add(K.expert(mx.take(xf, ti, axis=0), wk, experts[k]).astype(mx.float32))
        outs.append(K.F2(xf, routed, h_mid, post2, comb2, tr))
        fpres.append(ffn_pre)
    return outs + fpres


def _rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def test_manual_chain_equals_autodiff_per_tensor(setup):
    K, tr, banks, run, hs, pres, comps, sels, ad, idx, cots, cpre = setup
    R = len(hs)
    outs, fpres, store = run.forward(hs, pres, ad, idxs=idx)
    ref_out = composed(K, tr, banks, comps, sels, idx, hs, pres, ad)
    for r in range(R):
        assert _rel(outs[r], ref_out[r]) <= 1e-6 and _rel(fpres[r], ref_out[R + r]) <= 1e-6
    dh, dpre, grads = run.backward(hs, pres, ad, store, cots, cpre)

    def f(*args):
        return composed(K, tr, banks, comps, sels, idx, list(args[:R]), list(args[R:2 * R]), list(args[2 * R:]))
    _, ref = mx.vjp(f, hs + pres + ad, cots + cpre)
    names = [f"dh{r}" for r in range(R)] + [f"dpre{r}" for r in range(R)] + ["dA_q", "dB_q", "dA_o", "dB_o"]
    got = dh + dpre + grads
    errs = {n: _rel(g, e) for n, g, e in zip(names, got, ref)}
    assert all(v <= 1e-5 for v in errs.values()), errs


def test_lowmem_chain_equals_autodiff_per_tensor(setup):
    """backward_lowmem (token-chunked segment VJPs, attention recomputed after the MoE backward) == autodiff."""
    K, tr, banks, run, hs, pres, comps, sels, ad, idx, cots, cpre = setup
    R = len(hs)
    outs, fpres, store = run.forward(hs, pres, ad, idxs=idx)
    dh, dpre, grads = run.backward_lowmem(hs, pres, ad, store, cots, cpre, tc=16)

    def f(*args):
        return composed(K, tr, banks, comps, sels, idx, list(args[:R]), list(args[R:2 * R]), list(args[2 * R:]))
    _, ref = mx.vjp(f, hs + pres + ad, cots + cpre)
    names = [f"dh{r}" for r in range(R)] + [f"dpre{r}" for r in range(R)] + ["dA_q", "dB_q", "dA_o", "dB_o"]
    errs = {n: _rel(g, e) for n, g, e in zip(names, dh + dpre + grads, ref)}
    assert all(v <= 1e-5 for v in errs.values()), errs


def test_lora_grads_match_finite_differences(setup):
    K, tr, banks, run, hs, pres, comps, sels, ad, idx, cots, cpre = setup
    outs, fpres, store = run.forward(hs, pres, ad, idxs=idx)
    _, _, grads = run.backward(hs, pres, ad, store, cots, cpre)

    def loss(adx):
        o = composed(K, tr, banks, comps, sels, idx, hs, pres, adx)
        return sum((o[r] * cots[r]).sum() for r in range(len(hs))) + sum(
            (o[len(hs) + r] * cpre[r]).sum() for r in range(len(hs)))
    rng = np.random.default_rng(11)
    for ti in (1, 3):  # B_q and B_o
        v = mx.array(rng.standard_normal(ad[ti].shape).astype(np.float32))
        eps = 1e-2
        plus = [a if i != ti else a + eps * v for i, a in enumerate(ad)]
        minus = [a if i != ti else a - eps * v for i, a in enumerate(ad)]
        fd = (loss(plus) - loss(minus)).item() / (2 * eps)
        an = (grads[ti] * v).sum().item()
        assert abs(fd - an) / max(abs(an), 1e-9) <= 2e-2, (ti, fd, an)


def test_planted_old_ffn_post_bug_is_detected(setup):
    """The spike's ffn_post VJP with the routed output zeroed (R3a) gives a wrong d post2 — this must be visible."""
    K, tr, banks, run, hs, pres, comps, sels, ad, idx, cots, cpre = setup
    outs, fpres, store = run.forward(hs, pres, ad, idxs=idx)
    r = 0
    q, kv, attn_pre, post, comb = K.A1(hs[r], pres[r], ad[0], ad[1], tr, 2.0)
    o = K.core_fwd(q, kv, comps[r], sels[r], tr.sink, 16)
    h_mid = K.A2(o, hs[r], post, comb, ad[2], ad[3], tr, 2.0)
    xf, _, post2, comb2, _ = K.F1(h_mid, attn_pre, idx[r], tr)
    f = lambda a, b, c, d, e: K.F2(a, b, c, d, e, tr)
    _, good = mx.vjp(f, [xf, store["routed"][r], h_mid, post2, comb2], [cots[r]])
    _, bad = mx.vjp(f, [xf, mx.zeros_like(store["routed"][r]), h_mid, post2, comb2], [cots[r]])
    assert _rel(bad[3], good[3]) > 1e-2
