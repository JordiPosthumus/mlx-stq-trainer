"""CPU tests of the looped core (exl3_mlx.loop) on the REAL block.Layer with tiny synthetic weights (test_block_synthetic):

1. passes = 1 is the plain stqtrain.Model chain, bit for bit (forward and LoRA grads).
2. T = 2 and T = 3 at init (entry gates zero) give the plain model's log-probs bit for bit, tied and separate.
3. tied T = 2 at init: rows_grads' LoRA grads equal the plain model's (the loop is an identity with exact zero
   cross-pass cotangent); separate T = 2 at init: pass-1 LoRA grads equal the plain core grads and the pass-0 core
   grads are zero.
4. BPTT through passes: the manual looped backward agrees with central finite differences of the looped forward for
   every parameter group (prelude / core / coda LoRA, entry gs / gm / A / B, separate pass LoRA), at T = 2 and 3,
   in the fp32 policy with the activation quantizers as identity and the routes held fixed (smooth forward).
5. clip_and_adam_groups with one lr == stqtrain.clip_and_adam bit for bit; loop save/load round trip.
"""
import math

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import block
from exl3_mlx import loop as LP
from exl3_mlx import stqtrain as T
from test_block_synthetic import CFG, D, HD, NEXP, TOPK, SynthW, _inputs

LAYERS = (21, 22, 23, 24)
V = 96


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _lora(W, r=4, seed=1, b_std=0.05):
    g = np.random.default_rng(seed)
    d = {}
    for k in ("wq_a", "wq_b", "wkv", "wo_b", "w1", "w3", "w2"):
        din, dout = getattr(W, k).m.shape
        d[k] = (mx.array((g.uniform(-1, 1, (din, r)) / math.sqrt(din)).astype(np.float32)),
                mx.array((b_std * g.standard_normal((r, dout))).astype(np.float32)))
    din, dout = W.wo_a[0].m.shape
    d["wo_a"] = (mx.array((g.uniform(-1, 1, (len(W.wo_a), din, r)) / math.sqrt(din)).astype(np.float32)),
                 mx.array((b_std * g.standard_normal((len(W.wo_a), r, dout))).astype(np.float32)))
    return d


def _fix_routes(W, s_max=64):
    t = np.arange(s_max)[:, None]
    fixed = mx.array(((t * 3 + np.arange(TOPK)[None, :] * 2 + W.seed) % NEXP).astype(np.int32))
    W.gate.select = lambda scores: fixed[:scores.shape[0]]


def _model(core=(22, 24), passes=2, mode="tied", fp32=False, fixed_routes=False, seed0=10):
    weights = {}
    for i, L in enumerate(LAYERS):
        W = SynthW(seed=seed0 + i)
        W.seed = i
        if fixed_routes:
            _fix_routes(W)
        weights[L] = W
    g = np.random.default_rng(99)
    head = mx.array((0.05 * g.standard_normal((V, D))).astype(np.float32)).astype(mx.bfloat16)
    norm = mx.ones(D)

    def load_row(entry, n, comp=None):
        h, pre, st, _, _ = _inputs(int(entry), s=n)
        if fp32:
            h = h.astype(mx.float32)
            st = dict(st, shared_kv=[st["shared_kv"][0].astype(mx.float32)])
        return h, pre, st

    spec = LP.LoopSpec(core[0], core[1], passes=passes, lora_mode=mode, entry_rank=8, seed=7)
    m = LP.LoopModel.from_parts(spec, cfg={**CFG, "hidden_size": D}, layers=LAYERS, weights=weights, head=head,
                                norm=norm, load_row=load_row)
    return m


def _rows(n=2, s=(40, 33)):
    g = np.random.default_rng(5)
    return [{"entry": 100 + i, "input_ids": [int(x) for x in g.integers(0, V, s[i] + 1)], "loss_start": 5, "i": i}
            for i in range(n)]


def _all_lora(m, b_std=0.05):
    return {L: _lora(m.weights[L], seed=L, b_std=b_std) for L in m.layers}


def _eq(a, b):
    return all(mx.array_equal(x, y).item() for x, y in zip(a, b))


def _lp_eq(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))


def _sft(n):
    return lambda nll: np.full(nll.shape, np.float32(1.0 / n), np.float32)


# ------------------------------------------------------------------------------------------------ identity
def test_passes1_is_the_plain_chain():
    m = _model()
    m.passes = 1
    rows, lora = _rows(), _all_lora(m)
    assert _lp_eq(m.logprobs_batched(rows, lora, 2.0), T.Model.logprobs_batched(m, rows, lora, 2.0))
    fns = [_sft(len(r["input_ids"]) - r["loss_start"]) for r in rows]
    got = m.rows_grads(rows, lora, 2.0, fns)
    want = T.Model.rows_grads(m, rows, lora, 2.0, fns)
    for (g1, _), (g2, _) in zip(got, want):
        t1, t2 = T.lora_to_tensors(g1), T.lora_to_tensors(g2)
        assert set(t1) == set(t2) and all(np.array_equal(t1[k], t2[k]) for k in t1)


@pytest.mark.parametrize("mode", ["tied", "separate"])
@pytest.mark.parametrize("passes", [2, 3])
def test_loop_at_init_is_the_plain_model_bitwise(mode, passes):
    m = _model(passes=passes, mode=mode)
    rows, lora = _rows(), _all_lora(m)
    want = T.Model.logprobs_batched(m, rows, lora, 2.0)
    m.set_loop(LP.init_loop(m.spec, lora, D))
    assert _lp_eq(m.logprobs_batched(rows, lora, 2.0), want)
    assert _lp_eq([m.logprob(r, lora, 2.0) for r in rows], want)


def test_loop_with_open_gates_changes_the_output():
    m = _model()
    rows, lora = _rows(), _all_lora(m)
    loop = LP.init_loop(m.spec, lora, D)
    loop["entry"][1]["gs"] = mx.full((4, D), 0.5, dtype=mx.float32)
    m.set_loop(loop)
    a = m.logprobs_batched(rows, lora, 2.0)
    m.passes = 1
    b = m.logprobs_batched(rows, lora, 2.0)
    assert not _lp_eq(a, b)


def test_tied_grads_at_init_equal_the_plain_grads():
    m = _model(passes=2, mode="tied")
    rows, lora = _rows(), _all_lora(m)
    fns = [_sft(len(r["input_ids"]) - r["loss_start"]) for r in rows]
    want = T.Model.rows_grads(m, rows, lora, 2.0, fns)
    m.set_loop(LP.init_loop(m.spec, lora, D))
    got = m.rows_grads(rows, lora, 2.0, fns)
    for (g1, i1), (g2, i2) in zip(got, want):
        t1, t2 = T.lora_to_tensors(g1), T.lora_to_tensors(g2)
        assert set(t1) == set(t2)
        for k in t1:
            assert np.array_equal(t1[k], t2[k]), k
        assert np.array_equal(np.asarray(i1["logp"]), np.asarray(i2["logp"]))
        lg = i1["loop_grads"]
        assert set(lg) == set(LP.loop_to_tensors(m.loop))
        assert np.abs(lg["loop.entry.p1.gs"]).max() > 0  # the gate learns from step 0
        assert np.abs(lg["loop.entry.p1.gm"]).max() > 0


def test_separate_grads_at_init_route_the_plain_core_grad_to_pass1():
    m = _model(passes=2, mode="separate")
    rows, lora = _rows(), _all_lora(m)
    fns = [_sft(len(r["input_ids"]) - r["loss_start"]) for r in rows]
    want = T.Model.rows_grads(m, rows, lora, 2.0, fns)
    m.set_loop(LP.init_loop(m.spec, lora, D))
    got = m.rows_grads(rows, lora, 2.0, fns)
    for (g1, i1), (g2, _) in zip(got, want):
        for L in m.layers:
            w = T.lora_to_tensors({L: g2[L]})
            if L in m.core:
                own = T.lora_to_tensors({L: g1[L]})
                assert all(not np.any(own[k]) for k in own), L  # pass 0's output only feeds a closed gate
                p1 = {k: v for k, v in i1["loop_grads"].items() if k.startswith("loop.p1.")}
                for k, v in w.items():
                    assert np.array_equal(p1["loop.p1." + k], v), k
            else:
                got_t = T.lora_to_tensors({L: g1[L]})
                assert all(np.array_equal(got_t[k], w[k]) for k in w), L


# ------------------------------------------------------------------------------------------------ FD through passes
def _chain_loss(m, rows, lora, scale, c_h, c_p):
    hs, pres, state = m._load_rows(rows)
    hs, pres, _ = m._forward_rows(hs, pres, state, lora, scale, keep=False)
    tot = 0.0
    for h, p, ch, cp in zip(hs, pres, c_h, c_p):
        tot += float(mx.sum(h.astype(mx.float32) * ch).item()) + float(mx.sum(p * cp).item())
    return tot


def _chain_grads(m, rows, lora, scale, c_h, c_p):
    hs, pres, state = m._load_rows(rows)
    hs, pres, ctx = m._forward_rows(hs, pres, state, lora, scale, keep=True)
    per, lg = m._backward_rows(ctx, lora, scale, state, [c.astype(hs[0].dtype) for c in c_h], list(c_p))
    lt = {}
    for r in range(len(rows)):
        t = T.lora_to_tensors(per[r])
        lt = {k: lt.get(k, 0) + v for k, v in t.items()}
        t = m._loop_grads_np(lg[r])
        lt = {**lt, **{k: lt.get(k, 0) + v for k, v in t.items()}}
    return lt


def _perturb(m, lora, loop, key, dv):
    """(lora, loop) with flat tensor `key` moved by dv."""
    if LP.is_loop_key(key):
        t = LP.loop_to_tensors(loop)
        t[key] = (t[key] + dv).astype(np.float32)
        return lora, LP.tensors_to_loop(t, m.spec, block.SITES)
    t = T.lora_to_tensors(lora)
    t[key] = (t[key] + dv).astype(np.float32)
    return LP.lora_from_flat(t, m.layers), loop


@pytest.mark.parametrize("mode,passes", [("tied", 2), ("separate", 2), ("tied", 3)])
def test_bptt_matches_finite_differences(monkeypatch, mode, passes):
    monkeypatch.setattr(block, "quantize_activation", lambda x, kind="fp8": x)
    m = _model(passes=passes, mode=mode, fp32=True, fixed_routes=True)
    rows = _rows(n=1, s=(24,))
    lora = _all_lora(m, b_std=0.2)
    loop = LP.init_loop(m.spec, lora, D)
    g = np.random.default_rng(3)
    for q, e in loop["entry"].items():  # open gates so every path carries signal
        e["gs"] = mx.array((0.3 * g.standard_normal(e["gs"].shape)).astype(np.float32))
        e["gm"] = mx.array((0.3 * g.standard_normal(e["gm"].shape)).astype(np.float32))
        e["b"] = mx.array((0.05 * g.standard_normal(e["b"].shape)).astype(np.float32))
    if mode == "separate":
        for q in loop["lora"]:
            for L in loop["lora"][q]:
                loop["lora"][q][L] = _lora(m.weights[L], seed=1000 * q + L, b_std=0.2)
    m.set_loop(loop)
    s = len(rows[0]["input_ids"]) - 1
    c_h = [mx.array(g.standard_normal((s, 4, D)).astype(np.float32))]
    c_p = [mx.array(g.standard_normal((s, 4)).astype(np.float32))]
    grads = _chain_grads(m, rows, lora, 2.0, c_h, c_p)
    keys = [f"blocks.21.attn.linears.wq_a.lora_b", f"blocks.22.attn.linears.wo_b.lora_a",
            f"blocks.23.ffn.shared_experts.w2.lora_b", f"blocks.24.attn.linears.wkv.lora_b",
            "loop.entry.p1.gs", "loop.entry.p1.gm", "loop.entry.p1.a", "loop.entry.p1.b"]
    if passes == 3:
        keys += ["loop.entry.p2.gs", "loop.entry.p2.gm"]
    if mode == "separate":
        keys += ["loop.p1.blocks.22.attn.linears.wq_b.lora_b", "loop.p1.blocks.23.attn.linears.wq_a.lora_a"]
    allp = {**T.lora_to_tensors(lora), **LP.loop_to_tensors(loop)}
    worst = []
    for k in keys:
        worst.append(_fd_check(m, rows, lora, loop, k, allp[k], grads[k], c_h, c_p, g))
    worst.sort(reverse=True)
    assert worst[0][0] <= 1e-3, worst[:3]


def _fd_check(m, rows, lora, loop, k, x, gk, c_h, c_p, g):
    """Central FD with Richardson extrapolation over two steps (truncation error O(eps^4)) along v = unit(g_hat + r_hat):
    the analytic gradient's own direction plus a random one, so the directional derivative is far above the fp32
    roundoff of the ~1e2-magnitude loss (a purely random direction leaves the small entry derivatives in the noise)."""
    r = g.standard_normal(x.shape).astype(np.float32)
    v = gk / np.linalg.norm(gk) + r / np.linalg.norm(r)
    v = (v / np.linalg.norm(v)).astype(np.float32)
    base = max(float(np.sqrt(np.mean(x * x))), 1e-2) * math.sqrt(x.size)
    d = []
    for f in (1e-1, 5e-2, 2.5e-2):
        eps = f * base
        out = []
        for sg in (1, -1):
            l2, q2 = _perturb(m, lora, loop, k, (sg * eps * v).astype(np.float32))
            m.set_loop(q2)
            out.append(_chain_loss(m, rows, l2, 2.0, c_h, c_p))
        d.append((out[0] - out[1]) / (2 * eps))
    m.set_loop(loop)
    an = float(np.sum(gk * v, dtype=np.float64))
    # two Richardson estimates: the larger steps suit small derivatives (roundoff), the smaller ones strongly nonlinear
    # tensors (truncation); a wrong gradient misses both
    best = min(((4 * d[i + 1] - d[i]) / 3 for i in (0, 1)), key=lambda fd: abs(fd - an))
    return abs(best - an) / max(abs(best), abs(an), 1e-9), k, best, an


def test_dropping_the_cross_pass_gradient_goes_red(monkeypatch):
    """Planted defect: a backward that ignores d s_{p-1} (no BPTT) must disagree with FD on a prelude LoRA tensor."""
    monkeypatch.setattr(block, "quantize_activation", lambda x, kind="fp8": x)
    m = _model(passes=2, mode="tied", fp32=True, fixed_routes=True)
    rows = _rows(n=1, s=(24,))
    lora = _all_lora(m, b_std=0.2)
    loop = LP.init_loop(m.spec, lora, D)
    g = np.random.default_rng(4)
    loop["entry"][1]["gs"] = mx.array((0.5 + 0.1 * g.standard_normal((4, D))).astype(np.float32))
    m.set_loop(loop)
    s = len(rows[0]["input_ids"]) - 1
    c_h = [mx.array(g.standard_normal((s, 4, D)).astype(np.float32))]
    c_p = [mx.array(g.standard_normal((s, 4)).astype(np.float32))]
    good = _chain_grads(m, rows, lora, 2.0, c_h, c_p)
    real = LP.entry_vjp
    monkeypatch.setattr(LP, "entry_vjp", lambda a, s_, e, d, **k: (lambda o: (o[0], mx.zeros_like(o[1]), o[2]))(
        real(a, s_, e, d, **k)))
    bad = _chain_grads(m, rows, lora, 2.0, c_h, c_p)
    monkeypatch.setattr(LP, "entry_vjp", real)
    k = "blocks.22.attn.linears.wo_b.lora_b"  # a core LoRA: pass 0's share arrives only through d s_0
    x = T.lora_to_tensors(lora)[k]
    assert _fd_check(m, rows, lora, loop, k, x, good[k], c_h, c_p, np.random.default_rng(8))[0] <= 1e-3
    assert _fd_check(m, rows, lora, loop, k, x, bad[k], c_h, c_p, np.random.default_rng(8))[0] > 1e-2


# ------------------------------------------------------------------------------------------------ optimizer / io
def test_grouped_adam_with_one_lr_is_clip_and_adam_bitwise():
    g = np.random.default_rng(0)
    params = {"a": g.standard_normal((5, 3)).astype(np.float32), "loop.entry.p1.gs": g.standard_normal(7).astype(
        np.float32)}
    grads = {k: (10 * g.standard_normal(v.shape)).astype(np.float32) for k, v in params.items()}
    o1, o2 = T.new_opt(params), T.new_opt(params)
    p1, o1, s1 = T.clip_and_adam(dict(params), grads, 3, o1, lr=1e-4)
    p2, o2, s2 = LP.clip_and_adam_groups(dict(params), grads, 3, o2, lr_of=lambda k: 1e-4)
    assert all(np.array_equal(p1[k], p2[k]) for k in params) and s1["grad_norm"] == s2["grad_norm"]
    p3, _, _ = LP.clip_and_adam_groups(dict(params), grads, 3, T.new_opt(params),
                                       lr_of=lambda k: 3e-4 if LP.is_loop_key(k) else 1e-4)
    assert np.array_equal(p3["a"], p1["a"]) and not np.array_equal(p3["loop.entry.p1.gs"], p1["loop.entry.p1.gs"])


def test_group_clipping_gives_the_lora_keys_exactly_the_b20_update():
    """With group_of = is_loop_key the LoRA keys are clipped by their own norm: exactly T.clip_and_adam on the LoRA keys
    alone (the B20 step), however large the loop gradient is."""
    g = np.random.default_rng(1)
    lora = {"a": g.standard_normal((5, 3)).astype(np.float32), "b": g.standard_normal(4).astype(np.float32)}
    params = {**lora, "loop.entry.p1.gs": g.standard_normal(7).astype(np.float32)}
    grads = {k: (10 * g.standard_normal(v.shape)).astype(np.float32) for k, v in params.items()}
    grads["loop.entry.p1.gs"] *= 1000
    want, _, sw = T.clip_and_adam(dict(lora), {k: grads[k] for k in lora}, 3, T.new_opt(lora), lr=1e-4)
    got, _, sg = LP.clip_and_adam_groups(dict(params), grads, 3, T.new_opt(params),
                                         lr_of=lambda k: 3e-4 if LP.is_loop_key(k) else 1e-4, group_of=LP.is_loop_key)
    assert all(np.array_equal(got[k], want[k]) for k in lora)
    assert sg["clip_scale"] == sw["clip_scale"] and sg["clip_scale_loop"] < sg["clip_scale"]


@pytest.mark.parametrize("mode", ["tied", "separate"])
def test_save_load_round_trip(tmp_path, mode):
    m = _model(mode=mode, passes=3)
    lora = _all_lora(m)
    loop = LP.init_loop(m.spec, lora, D)
    LP.save_loop(tmp_path / "loop", m.spec, loop, training={"step": 1})
    spec, back = LP.load_loop(tmp_path / "loop", block.SITES)
    assert spec == m.spec
    a, b = LP.loop_to_tensors(loop), LP.loop_to_tensors(back)
    assert set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)
    (tmp_path / "loop" / "loop.safetensors").write_bytes(b"x" * 10)
    with pytest.raises(ValueError):
        LP.load_loop(tmp_path / "loop", block.SITES)


def test_spec_checks():
    with pytest.raises(ValueError):
        LP.LoopSpec(30, 41).check(range(21, 40))
    with pytest.raises(ValueError):
        LP.LoopSpec(28, 36, passes=1).check(range(21, 40))
    pre, core, coda = LP.LoopSpec(28, 36).check(range(21, 40)).split(range(21, 40))
    assert pre == tuple(range(21, 28)) and core == tuple(range(28, 36)) and coda == (36, 37, 38, 39)


@pytest.mark.parametrize("n_coda", [0, 1])
def test_stem_partial_coda_layers_freeze(tmp_path, n_coda):
    """Stem mode with coda_layers=coda[:n_coda]: final readout layers stay frozen (no coda_lora keys) while backward
    still flows through them into core_lora and entry gates, and save/load round-trips cleanly."""
    m = _model(core=(21, 23), passes=2, mode="stem", fixed_routes=True)
    assert m.coda == (23, 24)
    loop = m.new_loop(coda_layers=m.coda[:n_coda])
    assert sorted(loop["coda_lora"]) == list(m.coda[:n_coda])
    m.set_loop(loop)
    rows = _rows(n=1, s=(32,))
    none = {L: {} for L in m.layers}
    fns = [_sft(len(rows[0]["input_ids"]) - rows[0]["loss_start"])]
    (_, info), = m.rows_grads(rows, none, 2.0, fns)
    lg = info["loop_grads"]
    assert not any(k.startswith("loop.coda.blocks.24.") for k in lg)
    if n_coda == 0:
        assert not any(k.startswith("loop.coda.") for k in lg)
    else:
        assert any(k.startswith("loop.coda.blocks.23.") for k in lg)
    assert float(np.linalg.norm(lg["loop.entry.p1.gs"])) > 0.0
    assert any(float(np.linalg.norm(v)) > 0.0 for k, v in lg.items() if k.startswith("loop.core."))
    LP.save_loop(tmp_path / f"loop_{n_coda}", m.spec, loop, training={"step": 0})
    spec, back = LP.load_loop(tmp_path / f"loop_{n_coda}")
    assert spec == m.spec and sorted(back["coda_lora"]) == list(m.coda[:n_coda])
