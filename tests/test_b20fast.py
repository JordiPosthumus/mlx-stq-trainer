"""CPU tests of the b20fast speedup flags (block.set_fast / Model.fast_spec_batch / b20_r0_train --fast-*), on the
synthetic block harness of test_block_synthetic.py with a REAL expert-bank file read by the real LayerWeights.read_raw /
decode_raw (stq.decode, a Metal kernel, is replaced by a CPU stand-in: no GPU is touched), and on the fake-model trainer
harness of test_b20_sft_diff.py. What is asserted here:
  - every flag defaults OFF (block.FAST == FAST_DEFAULTS, no GEMM dtype override, no probe, trainer run.json unchanged);
  - prefetch / lazy_decode / expert_f32 / expert_cache_gb / spec_batch / rpp 4: bit-identical to OFF on the CPU stream;
  - group_rows and compile: close to OFF on the CPU (their bit-identity is a GPU property: tools/b20_fastpath_check.py);
  - the precision variant (gemm_dtype) moves the numbers (it is NOT exact) and set_fast() restores the fp32 path;
  - the GEMM probe and the instrumentation change nothing and see fp32 GEMM inputs on the default path."""
import json
import time
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_block_synthetic as SB  # noqa: E402
import test_b20_sft_diff as SD  # noqa: E402

from exl3_mlx import block, stq, stq_linear  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.block import Layer, LayerWeights  # noqa: E402

B = SD.B
mx.set_default_device(mx.cpu)


@pytest.fixture(autouse=True)
def _cpu_and_reset():
    block.set_fast()
    block.probe(False)
    with mx.stream(mx.cpu):
        yield
    block.set_fast()
    block.probe(False)


# ------------------------------------------------------------------------------------------------ packed synthetic layer
def _fake_decode(packed, dec):
    """CPU stand-in for the Metal decode: packed int16 [in/16, out/16, 256] -> fp16 M [in, out] (deterministic)."""
    p = np.array(packed).astype(np.float32)
    tk, tn, _ = p.shape
    m = p.reshape(tk, tn, 16, 16).transpose(0, 2, 1, 3).reshape(tk * 16, tn * 16) * np.float32(1e-4)
    return mx.array(m.astype(np.float16))


def _bank_file(tmp, layer=37, seed=0):
    g = np.random.default_rng(seed)
    t = {}
    for proj, (din, dout) in (("gate_proj", (SB.D, SB.INTER)), ("up_proj", (SB.D, SB.INTER)),
                              ("down_proj", (SB.INTER, SB.D))):
        base = f"model.layers.{layer}.mlp.switch_mlp.{proj}.g0"
        tr = g.integers(-500, 500, size=(SB.NEXP, din // 16, dout // 16, 256)).astype(np.int16).view(np.uint16)
        t[base + ".trellis"] = mx.array(tr)
        t[base + ".suh"] = mx.array((1 + 0.1 * g.standard_normal((SB.NEXP, din))).astype(np.float16))
        t[base + ".svh"] = mx.array((1 + 0.1 * g.standard_normal((SB.NEXP, dout))).astype(np.float16))
    p = tmp / f"model-layer-{layer}-{seed}.safetensors"
    mx.save_safetensors(str(p), t)
    return str(p)


class PackedW(SB.SynthW):
    """SynthW whose routed experts come from a real bank file through the real LayerWeights.read_raw / decode_raw."""
    expert = LayerWeights.expert
    read_raw = LayerWeights.read_raw
    decode_raw = LayerWeights.decode_raw

    def __init__(self, path, seed=0):
        super().__init__(seed)
        self.banks_path, self.expert_dec = path, None
        self.group_sizes = stq.layer_group_sizes(path, self.layer)


@pytest.fixture
def packed(tmp_path, monkeypatch):
    monkeypatch.setattr(stq, "decode", _fake_decode)
    return PackedW(_bank_file(tmp_path))


def _rows():
    return [SB._inputs(5), SB._inputs(6, s=40)]


def _flat(res):
    outs, nxt, dh, dp, g = res
    flat = list(outs) + list(nxt) + list(dh) + list(dp)
    for row in g:
        for k in sorted(row):
            flat.extend(row[k])
    return flat


def _same(a, b):
    return len(a) == len(b) and all(x.dtype == y.dtype and mx.array_equal(x, y).item() for x, y in zip(a, b))


def _close(a, b, tol=1e-4):
    for x, y in zip(a, b):
        x, y = np.array(x.astype(mx.float32)), np.array(y.astype(mx.float32))
        assert np.allclose(x, y, rtol=tol, atol=tol * max(1.0, float(np.abs(x).max()))), float(np.abs(x - y).max())


def _layer_run(W, lora, **flags):
    block.set_fast(**flags)
    try:
        return _flat(SB._run(W, lora, True, _rows()))
    finally:
        block.set_fast()


# ------------------------------------------------------------------------------------------------ defaults
def test_every_flag_defaults_off():
    assert block.FAST == block.FAST_DEFAULTS
    assert block.FAST_DEFAULTS == {"prefetch": 0, "lazy_decode": False, "expert_f32": False, "expert_cache_gb": 0.0,
                                   "group_rows": False, "compile": False, "gemm_dtype": None}
    assert stq_linear.GEMM_DTYPE is None and stq_linear.PROBE is None and block.PROBE_LOG is None
    a = B.parse_args(SD._argv())
    assert B.fast_config(a) == {} and a.fast_rpp is None
    with pytest.raises(ValueError):
        block.set_fast(bogus=1)
    with pytest.raises(ValueError):
        block.set_fast(gemm_dtype="float64")


def test_packed_harness_reads_the_bank_file(packed):
    block.STATS["bytes_read"] = 0
    ms = packed.expert(2)
    assert [m.m.shape for m in ms] == [(SB.D, SB.INTER), (SB.D, SB.INTER), (SB.INTER, SB.D)]
    assert all(m.m.dtype == mx.float16 and m.kind == "expert" for m in ms) and block.STATS["bytes_read"] > 0
    assert not mx.array_equal(ms[0].m, packed.expert(1)[0].m).item()


# ------------------------------------------------------------------------------------------------ exact flags (CPU)
@pytest.mark.parametrize("flags", [{"prefetch": 3}, {"lazy_decode": True}, {"expert_f32": True},
                                   {"expert_cache_gb": 1.0}, {"prefetch": 2, "lazy_decode": True, "expert_f32": True,
                                                              "expert_cache_gb": 1.0}])
def test_exact_flags_bit_identical_on_cpu(packed, flags):
    lora = SB._lora(packed)
    off = _layer_run(packed, lora)
    on = _layer_run(packed, lora, **flags)
    assert _same(off, on), flags


def test_expert_f32_widens_once_and_gemm_sees_fp32(packed):
    block.set_fast(expert_f32=True)
    ms = packed.expert(0)
    assert all(m.m.dtype == mx.float32 for m in ms)
    log = block.probe(True)
    mx.eval(block.swiglu_expert(mx.ones((3, SB.D), dtype=mx.bfloat16), None, ms, 10.0))
    assert {(k[3], k[4]) for k in log if k[0] == "expert"} == {("mlx.core.float32", "mlx.core.float32")}


def test_prefetch_reads_the_same_bytes(packed):
    lora = SB._lora(packed)
    block.STATS["bytes_read"] = 0
    _layer_run(packed, lora)
    b_off = block.STATS["bytes_read"]
    block.STATS["bytes_read"] = 0
    _layer_run(packed, lora, prefetch=2)
    assert block.STATS["bytes_read"] == b_off > 0


def test_expert_cache_hits_and_budget(packed):
    lora = SB._lora(packed)
    block.set_fast(expert_cache_gb=1.0)
    block.STATS["cache_hits"] = 0
    block.STATS["bytes_read"] = 0
    SB._run(packed, lora, True, _rows())  # forward reads every routed expert once; the backward hits the cache
    assert block.STATS["cache_hits"] > 0 and len(block._ECACHE) <= SB.NEXP
    reads = block.STATS["bytes_read"]
    SB._run(packed, lora, True, _rows())  # frozen banks: a second pass is served from the cache
    assert block.STATS["bytes_read"] == reads
    block.set_fast()
    assert not block._ECACHE and block._ECACHE_BYTES[0] == 0


def test_cache_put_evicts_other_layers_first_and_never_its_own_pass():
    block.clear_expert_cache()
    mk = lambda: [block.STQ(mx.zeros((10, 10), dtype=mx.float16), mx.zeros(10), mx.zeros(10)) for _ in range(3)]
    nb = 3 * (200 + 40 + 40)
    assert block._cache_put((("a", False), 0), mk(), 2 * nb) and block._cache_put((("a", False), 1), mk(), 2 * nb)
    assert block._cache_put((("b", False), 0), mk(), 2 * nb)  # evicts the oldest bank of layer a
    assert list(block._ECACHE) == [(("a", False), 1), (("b", False), 0)]
    assert block._cache_put((("b", False), 1), mk(), 2 * nb)  # evicts a/1, keeps b/0
    assert not block._cache_put((("b", False), 2), mk(), 2 * nb)  # only its own pass's banks are left: not cached
    assert list(block._ECACHE) == [(("b", False), 0), (("b", False), 1)] and block._ECACHE_BYTES[0] == 2 * nb
    block.clear_expert_cache()


def test_fast_paths_refuse_xexp():
    W = SB.SynthW()
    layer = Layer(W, 2.0)
    block.set_fast(group_rows=True)
    with pytest.raises(ValueError):
        layer._fast_moe({0: {}})


# ------------------------------------------------------------------------------------------------ GPU-decided flags
@pytest.mark.parametrize("flags", [{"group_rows": True}, {"compile": True}, {"group_rows": True, "prefetch": 2}])
def test_group_rows_and_compile_close_on_cpu(packed, flags):
    lora = SB._lora(packed)
    off = _layer_run(packed, lora)
    on = _layer_run(packed, lora, **flags)
    assert len(off) == len(on)
    _close(off, on)


def test_group_rows_single_row_is_the_per_row_path(packed):
    """One row per pass: every expert has one part, so group_rows takes the per-row path (bit-identical)."""
    lora = SB._lora(packed)
    block.set_fast()
    a = _flat(SB._run(packed, lora, True, [SB._inputs(9)]))
    block.set_fast(group_rows=True)
    b = _flat(SB._run(packed, lora, True, [SB._inputs(9)]))
    assert _same(a, b)


def test_compiled_activation_matches_eager_ops():
    g = np.random.default_rng(3)
    gate, up = (mx.array((4 * g.standard_normal((7, 16))).astype(np.float32)) for _ in range(2))
    w = mx.array(g.random((7, 1)).astype(np.float32))
    for lim, ww in ((10.0, w), (10.0, None), (0.0, w)):
        eg, eu = (mx.where(gate < lim, gate, lim), mx.clip(up, -lim, lim)) if lim > 0 else (gate, up)
        want = (eg * mx.sigmoid(eg)) * eu
        want = want * ww if ww is not None else want
        got = block._act_compiled(lim, ww is not None)(gate, up, *(() if ww is None else (ww,)))
        _close([want], [got], 1e-6)


# ------------------------------------------------------------------------------------------------ precision variant
def test_precision_variant_is_not_exact_and_resets(packed):
    lora = SB._lora(packed)
    off = _layer_run(packed, lora)
    for dt in ("float16", "bfloat16"):
        on = _layer_run(packed, lora, gemm_dtype=dt)
        assert not _same(off, on)
        _close(off[:2], on[:2], 5e-2)
    assert stq_linear.GEMM_DTYPE is None
    assert _same(off, _layer_run(packed, lora))


# ------------------------------------------------------------------------------------------------ probe
def test_probe_changes_nothing_and_sees_fp32_gemms(packed):
    lora = SB._lora(packed)
    off = _layer_run(packed, lora)
    log = block.probe(True)
    on = _layer_run(packed, lora)
    block.probe(False)
    assert _same(off, on)
    kinds = {k[0] for k in log}
    assert {"trunk", "expert", "lora"} <= kinds
    assert {(k[3], k[4]) for k in log} == {("mlx.core.float32", "mlx.core.float32")}
    assert any(k[5] for k in log) and any(not k[5] for k in log)  # GEMMs inside and outside the VJPs


# ------------------------------------------------------------------------------------------------ Model spec_batch
def test_spec_batch_equals_per_row_spec_layers(tmp_path, monkeypatch):
    import exl3_mlx.prefix.layers as PL
    calls = []

    def stub(W, hs, pres, states, engram_rows=None):  # per-row deterministic, writes the state like layer 20
        calls.append(len(hs))
        outs, ps = [], []
        for h, p, st in zip(hs, pres, states):
            n = h.shape[0]
            x = mx.broadcast_to(h[:, 0, :1].astype(mx.float32) * 0.5, (n, 128)).astype(mx.bfloat16)
            if hasattr(W, "comp_wkv"):
                W.comp_wkv(x)
            st["shared_kv"] = mx.ones((n, SD.CFG["head_dim"]), dtype=mx.bfloat16) * float(n)
            st["index_keys"] = mx.ones((n, SD.CFG["index_head_dim"]), dtype=mx.bfloat16)
            st["selected"] = mx.zeros((n, 4), dtype=mx.int32)
            st["candidates"] = mx.ones((n, 2), dtype=mx.uint8)
            outs.append(h * 2 + 1)
            ps.append(p * 3)
        return outs, ps, [None] * len(hs)
    monkeypatch.setattr(PL, "prefix_layer_group", stub)

    class _Comp:
        def __init__(self):
            self.comp_wkv = block.STQ(mx.full((128, 128), 0.01, dtype=mx.float16), mx.ones(128), mx.ones(128))
            self.ratio = 1

    m = SD._bare_model()
    m.spec_weights = {20: _Comp()}
    d1, d2 = SD._entry(tmp_path, 10), SD._entry(tmp_path, 12)
    rows = [{"entry": d1, "input_ids": list(range(10))}, {"entry": d2, "input_ids": list(range(12))}]
    comp = (mx.full((128, 2), 0.01), mx.full((2, 128), 0.5), 2.0)
    a = m._load_rows(rows, comp)
    assert calls == [1, 1]
    m.fast_spec_batch = True
    b = m._load_rows(rows, comp)
    assert calls == [1, 1, 2]  # one group call for the whole sub-batch
    for x, y in zip(a[0] + a[1], b[0] + b[1]):
        assert mx.array_equal(x, y).item()
    assert set(a[2]) == set(b[2]) and "comp_x" in b[2]
    for k in a[2]:
        assert all(mx.array_equal(x, y).item() for x, y in zip(a[2][k], b[2][k])), k


# ------------------------------------------------------------------------------------------------ trainer --fast-*
def test_step_grads_rpp_fold_is_row_order_and_rpp4_identical():
    class M:
        def __init__(self):
            self.calls = []

        def rows_grads(self, rows, lora, scale, fns):
            self.calls.append(len(rows))
            out = []
            for r in rows:
                g = {21: {"wq_a": (mx.array(np.full((2, 1), r["v"], np.float32)), mx.array(np.full((1, 2), 0.1, np.float32))),
                          "wo_b": (mx.array(np.full((2, 1), 1e-8, np.float32)), mx.array(np.full((1, 2), r["v"], np.float32)))}}
                out.append((g, {"route_flips_recompute": 0, "logp": np.full(3, -r["v"], np.float32)}))
            return out
    rows = [{"i": i, "v": v, "mask": np.ones(3, bool)} for i, v in enumerate((1e8, 1.0, -1e8, 3e-3))]
    fns = [B.sft_diff_scale(r["mask"]) for r in rows]
    seen = []
    m2, m4 = M(), M()
    a2 = B.step_grads(m2, rows, fns, None, 2.0, 2, row_hook=lambda i, r, gt, info: seen.append(i))
    a4 = B.step_grads(m4, rows, fns, None, 2.0, 4)
    assert m2.calls == [2, 2] and m4.calls == [4] and seen == [0, 1, 2, 3]
    assert all(np.array_equal(a2[0][k], a4[0][k]) for k in a2[0]) and a2[1:] == a4[1:]
    k = "blocks.21.attn.linears.wq_a.lora_a"
    want = np.float32(np.float32(np.float32(1e8) + np.float32(1.0)) + np.float32(-1e8)) + np.float32(3e-3)
    assert a2[0][k][0, 0] == want  # ((g0 + g1) + g2) + g3 in fp32


def _main_run(tmp_path, monkeypatch, name, extra):
    SD._patch(monkeypatch)
    out = tmp_path / name
    (tmp_path / f"d-{name}").mkdir()
    B.main(SD._setup(tmp_path / f"d-{name}") + ["--out", str(out), "--smoke", "--max-steps", "3"] + extra)
    return out


def test_main_fast_rpp4_and_flags_identical_on_the_fake(tmp_path, monkeypatch):
    applied = []
    real_apply = B.apply_fast

    def spy(on, model):
        applied.append(dict(on))
        rpp = real_apply(on, model)
        applied.append(dict(block.FAST))
        return rpp
    monkeypatch.setattr(B, "apply_fast", spy)
    o0 = _main_run(tmp_path, monkeypatch, "off", [])
    o1 = _main_run(tmp_path, monkeypatch, "on", ["--fast-rpp", "4", "--fast-prefetch", "2", "--fast-lazy-decode",
                                                  "--fast-expert-f32"])
    block.set_fast()
    r0, r1 = (json.loads((o / "run.json").read_text()) for o in (o0, o1))
    assert "fast" not in r0 and not any(k.startswith("fast_") for k in r0["args"])  # all off: the original run.json
    assert r1["fast"] == {"fast_rpp": 4, "fast_prefetch": 2, "fast_lazy_decode": True, "fast_expert_f32": True}
    assert applied[0]["fast_rpp"] == 4 and applied[1]["prefetch"] == 2 and applied[1]["lazy_decode"]
    s0 = [{k: e[k] for k in ("loss", "grad_norm", "tokens", "masked_tokens")} for e in SD._log(o0) if e["event"] == "step"]
    s1 = [{k: e[k] for k in ("loss", "grad_norm", "tokens", "masked_tokens")} for e in SD._log(o1) if e["event"] == "step"]
    assert s0 == s1 and len(s0) == 3
    a0 = T.load_tensors(o0 / "ckpt" / "step-000003" / "adapter" / "adapter.safetensors")
    a1 = T.load_tensors(o1 / "ckpt" / "step-000003" / "adapter" / "adapter.safetensors")
    assert set(a0) == set(a1) and all(np.array_equal(a0[k], a1[k]) for k in a0)


def test_main_refuses_bad_rpp(tmp_path, monkeypatch):
    SD._patch(monkeypatch)
    with pytest.raises(SystemExit):
        B.main(SD._setup(tmp_path) + ["--out", str(tmp_path / "x"), "--smoke", "--max-steps", "1", "--fast-rpp", "3"])


# ------------------------------------------------------------------------------------------------ fastpath tool (CPU)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import b20_fastpath_check as FC  # noqa: E402


def _fake_setup():
    m = SD.FakeB20("p", range(21, 40), 20, (20,))
    lora = T.init_lora(m.weights, m.layers, SD.SITES8, 2, 7)
    lora = {L: {s: (a, b + 0.01) for s, (a, b) in d.items()} for L, d in lora.items()}
    rows = []
    for i in range(4):
        n = 12 + i
        mask = np.zeros(n, bool)
        mask[2:5 + i] = True
        rows.append({"i": i, "role": "pos", "input_ids": list(range(100 * i, 100 * i + n + 3)), "loss_start": 3,
                     "mask": mask, "entry": "e"})
    return m, lora, rows, [B.sft_diff_scale(r["mask"]) for r in rows]


def test_fastpath_run_variant_and_compare_to_ref(tmp_path):
    m, lora, rows, fns = _fake_setup()
    res = {}
    for name, flags in (("off_a", {}), ("off_b", {}), ("rpp4", {"fast_rpp": 4})):
        d = tmp_path / name
        d.mkdir()
        FC._LOGP_DIR[0] = str(d)
        rec, acc = FC.run_variant(B, m, lora, 2.0, rows, fns, name, flags)
        if name != "off_a":
            rec["vs_ref"] = FC.compare_to_ref(rec, acc, tmp_path / "off_a", d)
        FC.save(d, rec, acc, {"fake": True}, {"fake": True})
        res[name] = rec
    assert res["off_a"]["rpp"] == 2 and res["rpp4"]["rpp"] == 4 and block.FAST == block.FAST_DEFAULTS
    assert res["off_b"]["vs_ref"]["byte_identical"] and res["rpp4"]["vs_ref"]["byte_identical"]
    assert len(res["off_a"]["rows"]) == 4 and all(r["tensor_sha"] for r in res["off_a"]["rows"])
    # a perturbed run is caught
    d = tmp_path / "group_rows"
    d.mkdir()
    FC._LOGP_DIR[0] = str(d)
    lora2 = {L: dict(dd) for L, dd in lora.items()}
    a, b = lora2[30]["wq_a"]
    lora2[30]["wq_a"] = (a, b * 1.001)
    rec, acc = FC.run_variant(B, m, lora2, 2.0, rows, fns, "group_rows", {"fast_group_rows": True})
    rec["vs_ref"] = FC.compare_to_ref(rec, acc, tmp_path / "off_a", d)
    FC.save(d, rec, acc, {}, {})
    assert not rec["vs_ref"]["byte_identical"] and rec["vs_ref"]["max_abs_dloss"] > 0
    text, v = FC.marker_text({p.name: p for p in tmp_path.iterdir()} | {"off": tmp_path / "off_a"})
    assert v["det"]["byte_identical"] and v["items"]["rpp4"]["verdict"] == "PASS"
    assert v["items"]["group_rows"]["verdict"].startswith("FAIL") and "lazy_decode" in text and "not run" in text


def test_fastpath_verdict_spread_and_precision(tmp_path):
    def rec(name, t, ident, rl2, dloss, routes=True):
        d = tmp_path / name
        d.mkdir()
        r = {"variant": name, "t_step_s": t, "peak_gb": 1.0, "acc_nonfinite": 0,
             "vs_ref": {"byte_identical": ident, "max_rel_l2": rl2, "median_rel_l2": rl2, "worst_tensor": "k",
                        "comp_wkv_rel_l2": {"c": rl2}, "max_abs_dloss": dloss, "max_rel_dloss": dloss,
                        "routes_equal": routes, "n_tensors_differing": 0 if ident else 3, "n_tensors": 9}}
        (d / "result.json").write_text(json.dumps({"record": r}))
    rec("off_a", 100.0, True, 0.0, 0.0)
    rec("off_b", 90.0, False, 1e-6, 1e-7)
    rec("rpp4", 60.0, False, 5e-7, 5e-8)
    rec("compile", 80.0, False, 1e-3, 1e-7)
    rec("prec_bf16", 45.0, False, 2e-2, 1e-3)
    d = {p.name: p for p in tmp_path.iterdir()}
    d["off"] = d["off_a"]
    text, v = FC.marker_text(d)
    assert v["items"]["rpp4"]["verdict"].startswith("PASS-SPREAD") and v["items"]["rpp4"]["speedup"] == 1.5
    assert v["items"]["compile"]["verdict"].startswith("FAIL")
    assert v["precision"]["prec_bf16"]["verdict"].startswith("NOT ADOPTED") and "NOT ADOPTED speedup x2.000" in text
    out = tmp_path / "MARK"
    FC.main(["compare", "--results", str(tmp_path), "--marker", str(out)])
    assert out.read_text().startswith("B20_FASTPATH")
    rec("lazy_decode", 70.0, True, 0.0, 0.0)
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        FC.main(["passflags", "--results", str(tmp_path)])
    assert json.loads(buf.getvalue()) == {"fast_rpp": 4, "fast_lazy_decode": True}


@pytest.mark.parametrize("mode", ["abort", "deadline"])
def test_guard_exits_by_itself(tmp_path, mode):
    import subprocess
    ab = tmp_path / "ABORT"
    if mode == "abort":
        ab.write_text("x")
    code = (f"import sys, time; sys.path.insert(0, {str(Path(FC.__file__).parent)!r}); import b20_fastpath_check as FC; "
            f"FC.Guard({str(tmp_path)!r}, {30 if mode == 'abort' else 1}, {str(ab)!r}); time.sleep(20)")
    t0 = time.time()
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=60)
    assert time.time() - t0 < 15
    if mode == "abort":
        assert p.returncode == 75 and (tmp_path / "ABORTED").exists()
    else:
        assert p.returncode != 0 and b"Timeout" in p.stderr


def test_profile_microbench_and_table_on_cpu(packed):
    import b20_profile_step as PS
    lora = SB._lora(packed)
    for k in list(block.STATS):
        block.STATS[k] = 0 if isinstance(block.STATS[k], int) else 0.0
    block.PROF.clear()
    log = block.probe(True)
    SB._run(packed, lora, True, _rows())
    block.probe(False)
    probe = [list(k) + v for k, v in log.items()]
    rec = {"stats": dict(block.STATS), "prof": dict(block.PROF), "t_step_s": 5.0, "rpp": 2, "peak_gb": 1.0,
           "probe": probe}
    micro = {"eval_cost_s": PS.eval_cost(5), "attribution": PS.attribute(probe, budget_s=30.0),
             "gemm_dtypes": {"tiny": PS.bench_gemm_dtypes(8, 128, 256)}}
    assert all("est_s" in a for a in micro["attribution"])
    assert PS.bench_stq(8, 128, 256, True) > 0 and PS.bench_lora(8, 128, 4, True) > 0
    env = {"host": "h", "device": {"device_name": "cpu", "architecture": "x"}, "macos": "x", "mlx": "x"}
    setup = {"row_ids": [1], "group_ids": [2], "tokens": [3], "masked": [1], "adapter": "/a/b/adapter",
             "adapter_sha256": "0" * 64, "tier": {"fp32_matmul_rel_err": 1e-7}}
    txt = PS.table(rec, setup, env, micro)
    assert txt.startswith("B20_PROFILE") and "TOTAL 5.0 s/step" in txt and "float32xfloat32" in txt
    assert "attributed GEMM time" in txt and "GEMM tiny" in txt


def _tool_setup(tmp_path, monkeypatch):
    """The fake-model trainer harness behind the GPU tools' setup(): fake entries / data / bindings + an exported adapter."""
    import faulthandler
    SD._patch(monkeypatch)
    monkeypatch.setattr(FC, "env_info", lambda: {"host": "fake", "device": {"device_name": "fake"}, "macos": "x",
                                                 "mlx": "x", "MLX_METAL_GPU_ARCH": None})
    argv = SD._setup(tmp_path)
    a = dict(zip(argv[0::2], argv[1::2]))
    m = SD.FakeB20("p", range(21, 40), 20, (20,))
    lora = T.init_lora(m.weights, m.layers, SD.SITES8, 64, 3)
    lora = {L: {s: (x, y + 0.01) for s, (x, y) in d.items()} for L, d in lora.items()}
    T.export_adapter(lora, tmp_path / "adapter", rank=64, alpha=128.0, base_identity={"fake": True})
    common = ["--pack", a["--pack"], "--entries", a["--entries"], "--data", a["--data"], "--data-sha", a["--data-sha"],
              "--adapter", str(tmp_path / "adapter"), "--train-bindings", a["--train-bindings"],
              "--out-dir", str(tmp_path / "out"), "--ddiff-probe", "unused"]
    return common, faulthandler


def test_fastpath_cmd_run_end_to_end_on_the_fake(tmp_path, monkeypatch):
    common, fh = _tool_setup(tmp_path, monkeypatch)
    try:
        assert FC.main(["run", "--variant", "off_a"] + common) == 0
        assert FC.main(["run", "--variant", "rpp4", "--ref-dir", str(tmp_path / "out" / "off_a")] + common) == 0
        assert FC.main(["run", "--variant", "combined", "--flags", '{"fast_rpp": 4, "fast_lazy_decode": true}',
                        "--ref-dir", str(tmp_path / "out" / "off_a")] + common) == 0
        with pytest.raises(SystemExit):  # never overwritten
            FC.main(["run", "--variant", "rpp4"] + common)
    finally:
        fh.cancel_dump_traceback_later()
    r = json.loads((tmp_path / "out" / "rpp4" / "result.json").read_text())
    assert r["record"]["vs_ref"]["byte_identical"] and r["record"]["rpp"] == 4 and len(r["setup"]["row_ids"]) == 4
    c = json.loads((tmp_path / "out" / "combined" / "result.json").read_text())["record"]
    assert c["flags"] == {"fast_rpp": 4, "fast_lazy_decode": True} and c["fast_state"]["lazy_decode"] is True and c["rpp"] == 4
    assert block.FAST == block.FAST_DEFAULTS
    text, v = FC.marker_text({"off": tmp_path / "out" / "off_a", "rpp4": tmp_path / "out" / "rpp4",
                              "combined": tmp_path / "out" / "combined"})
    assert v["items"]["rpp4"]["verdict"] == "PASS" and v["items"]["combined"]["verdict"] == "PASS"


def test_profile_main_end_to_end_on_the_fake(tmp_path, monkeypatch):
    import b20_profile_step as PS
    common, fh = _tool_setup(tmp_path, monkeypatch)
    monkeypatch.setattr(PS, "bench_gemm_dtypes", lambda m, k, n: PS.bench_gemm_dtypes.__wrapped__(8, 128, 256)
                        if hasattr(PS.bench_gemm_dtypes, "__wrapped__") else {
                            "fp32_resident": 1e-3, "fp32_cast_per_call": 2e-3, "fp16": 5e-4, "bf16": 5e-4,
                            "rel_err_vs_f64": {"fp32": 1e-7, "fp16": 1e-3, "bf16": 1e-2},
                            "speedup_fp16_vs_trainer": 4.0, "speedup_bf16_vs_trainer": 4.0,
                            "speedup_fp32_resident_vs_trainer": 2.0})
    try:
        assert PS.main(common) == 0
    finally:
        fh.cancel_dump_traceback_later()
    d = tmp_path / "out" / "off_a"
    assert (d / "result.json").exists() and (d / "acc.npz").exists()
    txt = (d / "profile.txt").read_text()
    assert txt.startswith("B20_PROFILE") and "s/step" in txt and "GEMM trunk wq_b" in txt
