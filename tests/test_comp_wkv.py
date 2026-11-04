"""comp_wkv: LoRA on the ratio-1 compressor projection of the spec kv source (layer 20), i.e. the compressed KV that layers
21..39 read. Fast tests: the compressed-KV VJP of the sparse core against MLX autodiff, the flag leaves dq / dwindow bit
for bit, the export / reload of a comp_wkv adapter. Real-pack tests (SV_REAL=1, CPU stream, the mlx view of the
STQ 1.75 pack in SV_MLXVIEW): a layer's backward uses its own selection after a later index source overwrote the state;
the B20 Model end to end (zero-B bit-exact, a live pair moves the logits, comp_tail == the spec forward's shared_kv,
the comp_wkv gradient from a loss at layer 39 is nonzero, d shared_kv matches a finite difference)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import block, sparse as S
from exl3_mlx import stqtrain as T

mx.set_default_device(mx.cpu)
REAL = os.environ.get("SV_REAL") == "1"
VIEW = os.environ.get("SV_MLXVIEW", "")


def _core_case(seed, s=40, h=4, d=16, c=24, k=6, ws=8):
    g = np.random.default_rng(seed)
    q = mx.array(g.normal(size=(s, h, d)).astype(np.float32))
    win = mx.array(g.normal(size=(s, d)).astype(np.float32))
    comp = mx.array(g.normal(size=(c, d)).astype(np.float32))
    sel = np.full((s, k), -1, np.int32)
    for i in range(s):  # distinct rows per query, causal-ish, pads last; queries share rows (collisions across queries)
        vis = min(c, i // 2 + 1)
        pick = np.sort(g.choice(vis, size=min(k, vis), replace=False))
        sel[i, :len(pick)] = pick
    sink = mx.array(g.normal(size=(h,)).astype(np.float32))
    cot = mx.array(g.normal(size=(s, h, d)).astype(np.float32))
    return q, win, comp, mx.array(sel), sink, cot, ws


@pytest.mark.parametrize("seed", [0, 1])
def test_core_backward_compressed_grad_matches_autodiff(seed):
    q, win, comp, sel, sink, cot, ws = _core_case(seed)
    qc = 16

    def f(cmp):
        outs = [S._tile(q[a:min(a + qc, q.shape[0])], win, cmp, sel[a:min(a + qc, q.shape[0])], sink, a, ws)[0]
                for a in range(0, q.shape[0], qc)]
        return mx.concatenate(outs, axis=0)

    _, (want,) = mx.vjp(f, [comp], [cot])
    dq, dw, got = S.core_backward(cot, q, win, comp, sel, sink, ws, qc, need_compressed=True)
    assert got.dtype == mx.float32 and got.shape == comp.shape
    np.testing.assert_allclose(np.array(got), np.array(want), rtol=1e-4, atol=1e-5)
    assert float(mx.abs(got).max()) > 0


def test_compressed_flag_leaves_dq_and_dwindow_bit_identical():
    q, win, comp, sel, sink, cot, ws = _core_case(3)
    a = S.core_backward(cot, q, win, comp, sel, sink, ws, 16)
    b = S.core_backward(cot, q, win, comp, sel, sink, ws, 16, need_compressed=True)
    assert len(a) == 2 and len(b) == 3
    assert np.array_equal(np.array(a[0]), np.array(b[0])) and np.array_equal(np.array(a[1]), np.array(b[1]))
    rows = np.unique(np.array(sel)[np.array(sel) >= 0])
    unread = np.setdiff1d(np.arange(comp.shape[0]), rows)
    assert np.all(np.array(b[2])[unread] == 0)  # a compressed row no query selected gets no gradient


def _toy_lora(rank=2):
    g = np.random.default_rng(5)
    r = lambda *s: mx.array(g.normal(size=s).astype(np.float32))  # noqa: E731
    return {21: {"wq_a": (r(8, rank), r(rank, 4)), "wo_b": (r(6, rank), r(rank, 8))},
            20: {T.COMP: (r(8, rank), r(rank, 5))}}


def test_export_comp_wkv_on_its_own_layer_list_and_reload(tmp_path):
    lora = _toy_lora()
    cfg = T.export_adapter(lora, tmp_path / "ad", rank=2, alpha=4.0, base_identity={})
    assert cfg["format"] == T.FORMAT_WIDE and cfg["adapter_layers"] == [21] and cfg["comp_wkv_layers"] == [20]
    assert cfg["targets"] == sorted(["comp_wkv", "wq_a", "wo_b"])
    tens = T.load_tensors(tmp_path / "ad" / "adapter.safetensors")
    assert "blocks.20.attn.compressor.wkv.lora_a" in tens and T.comp_layers(tens) == [20]
    back = T.tensors_to_lora(tens, [21], ["wq_a", "wo_b"])
    assert set(back) == {20, 21} and set(back[20]) == {T.COMP}
    assert np.array_equal(np.array(back[20][T.COMP][1]), np.array(lora[20][T.COMP][1]))
    # without a comp_wkv pair the export is exactly the old one (no comp_wkv_layers key, no target)
    cfg0 = T.export_adapter({21: lora[21]}, tmp_path / "ad0", rank=2, alpha=4.0, base_identity={})
    assert "comp_wkv_layers" not in cfg0 and "comp_wkv" not in cfg0.get("targets", [])
    with pytest.raises(ValueError):  # comp_wkv alone breaks the wide1 contract (wq_a / wo_b layers)
        T.export_adapter({20: lora[20]}, tmp_path / "ad1", rank=2, alpha=4.0, base_identity={})


# ---------------------------------------------------------------------------------------------------- real pack (CPU)
needs_real = pytest.mark.skipif(not (REAL and VIEW), reason="SV_REAL=1 and SV_MLXVIEW=<mlx view of the STQ pack>")


def _cfg():
    return json.loads((Path(VIEW) / "config.json").read_text())["text_config"]


@needs_real
def test_layer_backward_uses_its_own_selection_after_a_later_index_source_overwrites_state():
    c = _cfg()
    trunk = T.stq.quant_from_config(f"{VIEW}/config.json", "trunk_quant")
    expert = T.stq.quant_from_config(f"{VIEW}/config.json", "expert_quant")
    L = 23  # a ratio-1 consumer that is not an index source
    assert L not in c["index_source_layer_ids"] and c["compress_ratios"][L] == 1
    W = block.LayerWeights(VIEW, L, c, trunk, expert)
    g = np.random.default_rng(7)
    n = 24
    h = mx.array(g.normal(size=(n, c["hc_mult"], c["hidden_size"])).astype(np.float32) * 0.5).astype(mx.bfloat16)
    pre = mx.array(np.full((n, c["hc_mult"]), 1.0 / c["hc_mult"], np.float32))
    kv = mx.array(g.normal(size=(n, c["head_dim"])).astype(np.float32)).astype(mx.bfloat16)
    sel = mx.array(np.array([[j for j in range(min(i + 1, 4))] + [-1] * (4 - min(i + 1, 4)) for i in range(n)], np.int32))
    lora = T.init_lora({L: W}, [L], ("wq_a", "wo_b"), 4, 1)[L]
    lora = {k: (a, mx.array(g.normal(size=b.shape).astype(np.float32) * 0.01)) for k, (a, b) in lora.items()}
    dout = [mx.array(g.normal(size=h.shape).astype(np.float32) * 0.01).astype(mx.bfloat16)]

    def run(clobber):
        state = {"shared_kv": [kv], "index_keys": [mx.zeros((n, 1), mx.bfloat16)],
                 "candidates": [mx.zeros((n, 0), mx.uint8)], "selected": [sel]}
        layer = block.Layer(W, 2.0)
        _, _, store = layer.forward([h], [pre], lora, state)
        if clobber:  # what a later index source (24) does to the shared state before this layer's backward
            state["selected"][0] = mx.array(np.array([[n - 1 - j for j in range(4)] for _ in range(n)], np.int32) % n)
        state["d_shared_kv"] = [mx.zeros(kv.shape, dtype=mx.float32)]
        dh, dp, gr = layer.backward([h], [pre], lora, state, store, dout, None)
        return np.array(dh[0].astype(mx.float32)), np.array(gr["wq_a"][1]), np.array(state["d_shared_kv"][0])

    a, b = run(False), run(True)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    assert np.abs(a[2]).max() > 0  # the consumer's d shared_kv is live


def _boundary20_entry(tmp, ids):
    """layers 0..19 of the MLX prefix port on `ids` -> an exl3-frozen-prefix-disk-v1-shaped state.safetensors."""
    from exl3_mlx.prefix import engram_rows as er
    from exl3_mlx.prefix.producer import MlxPrefixProducer
    c = _cfg()
    pack = Path(os.path.realpath(Path(VIEW) / "config.json")).parent
    files = {}
    for name in sorted(os.listdir(pack)):
        if name.startswith("engram-model-"):
            with open(pack / name, "rb") as f:
                hdr = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            files.update({L: str(pack / name) for L in c["engram_layer_ids"] if f"layers.{L}.engram.embed.weight" in hdr})
    src = er.SushiContainer(files, c)
    manifest = json.loads((Path(VIEW) / "engram" / "engram-manifest.json").read_text())
    prod = MlxPrefixProducer(VIEW, c, globals_path=f"{VIEW}/model-globals.safetensors", engram_source=src,
                             token_map=er.load_token_map(VIEW, c), layout=er.layout_from_manifest(c, manifest),
                             boundary=20)
    hs, pres, sts = prod.run([np.array(ids[:-1], np.int64)], log=lambda *_: None)
    st = sts[0]
    d = Path(tmp) / "entry"
    d.mkdir()
    mx.save_safetensors(str(d / "state.safetensors"), {
        "h": hs[0][None], "pre": pres[0].astype(mx.float32)[None], "kv0": st["shared_kv"][None],
        "kv1": st["index_keys"][None], "kv2": mx.zeros((1, len(ids) - 1, 0), mx.int32),
        "kv3": mx.zeros((1, 0, 0), mx.uint8)})
    return str(d)


@needs_real
def test_b20_model_comp_wkv_end_to_end(tmp_path):
    c = _cfg()
    rows = [json.loads(x) for x in open(os.environ["SV_PROMPTS"])]
    ids = (rows[0]["prompt_ids"] + rows[0]["continuation_ids"])[:33]
    entry = _boundary20_entry(tmp_path, ids)
    m = T.Model(VIEW, layers=tuple(range(21, 40)), boundary=20, frozen_spec_layers=(20,))
    row = {"entry": entry, "input_ids": ids, "loss_start": 16}
    sites = ("wq_a", "wo_b")
    lora = T.init_lora(m.weights, m.layers, sites, 8, 3)  # B = 0 on the core sites: the comp path alone moves anything
    sc = 2.0
    base = m.logprobs_batched([row], lora, sc)[0]
    T.init_comp_lora(lora, m.spec_weights[20], 20, 8, 11)
    zero = m.logprobs_batched([row], lora, sc)[0]
    assert np.array_equal(base, zero), "a zero-B comp_wkv pair must be the base model bit for bit"
    a, _ = lora[20][T.COMP]
    g = np.random.default_rng(12)
    lora[20][T.COMP] = (a, mx.array(g.uniform(-0.05, 0.05, (8, c["head_dim"])).astype(np.float32)))
    live = m.logprobs_batched([row], lora, sc)[0]
    assert np.abs(live - base).max() > 1e-3, "a live comp_wkv pair must move layer-39 logprobs"

    # comp_tail reproduces the spec forward's shared_kv bit for bit
    h, pre, state = m.load_row(entry, len(ids) - 1, m._comp_for(lora, sc))
    W = m.spec_weights[20]
    kv = T.comp_tail(W, state["comp_x"][0], *lora[20][T.COMP], sc, c)
    assert np.array_equal(np.array(kv.view(mx.uint16)), np.array(state["shared_kv"][0].view(mx.uint16)))

    # the gradient from a loss at layer 39 reaches comp_wkv
    ones = lambda x: np.ones_like(x)  # noqa: E731  d (sum NLL)
    (gr, info), = m.rows_grads([row], lora, sc, [ones])
    da, db = gr[20][T.COMP]
    assert np.isfinite(np.array(da)).all() and np.isfinite(np.array(db)).all()
    assert float(mx.abs(db).max()) > 0 and float(mx.abs(da).max()) > 0
    dkv = np.array(m.last_d_shared_kv[0])

    # d shared_kv against a central difference of sum NLL along a direction on the shared kv the consumers read
    def loss(sign):
        """sum NLL with shared_kv + sign * delta (rounded to bf16 as the consumers read it); returns (loss, the
        realized fp32 perturbation)."""
        hs, pres, st = m._load_rows([row], m._comp_for(lora, sc))
        kv0 = st["shared_kv"][0]
        kv1 = (kv0.astype(mx.float32) + sign * delta).astype(mx.bfloat16)
        st["shared_kv"] = [kv1]
        for L in m.layers:
            hs, pres, _ = block.Layer(m.weights[L], sc, keep_ffn_side=False).forward(hs, pres, lora[L], st)
        nll, *_ = T.row_head_tokens(hs[0], pres[0], m.norm, c["rms_norm_eps"], ids, 16, m.head, np.zeros_like)
        return float(np.sum(nll)), np.array(kv1.astype(mx.float32) - kv0.astype(mx.float32))

    flat_top = np.argsort(-np.abs(dkv).ravel())[:64]  # the 64 largest-gradient elements, 8 bf16 ulps-ish each
    v = np.zeros(dkv.size, np.float32)
    v[flat_top] = np.sign(dkv.ravel()[flat_top]) * 0.0625
    delta = mx.array(v.reshape(dkv.shape))
    lp, dp = loss(1.0)
    lm, dm = loss(-1.0)
    fd = lp - lm
    an = float((dkv * (dp - dm)).sum())  # first-order prediction with the realized (rounded) perturbations
    with open(os.environ.get("SV_REPORT", "/dev/null"), "a") as f:
        f.write(json.dumps({"fd_loss_diff": fd, "analytic": an, "max_dlogp_live": float(np.abs(live - base).max()),
                            "db_absmax": float(mx.abs(db).max()), "da_absmax": float(mx.abs(da).max()),
                            "dkv_absmax": float(np.abs(dkv).max()), "dkv_rows_live": int((np.abs(dkv).sum(-1) > 0).sum()),
                            "n_rows": int(dkv.shape[0])}) + "\n")
    assert np.sign(fd) == np.sign(an) and abs(fd - an) <= 0.3 * abs(an), (fd, an)
