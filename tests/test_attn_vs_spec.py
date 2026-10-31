"""rope / sparse core / index selection vs the pinned spec (fixtures/attn from tools/make_attn_fixtures.py, torch CPU,
real text_config). rope tables: bitwise sha256. rope(x): bitwise. Selection: integer equality (planted exact ties
exercise the low-position tie policy). Core forward/backward: fp32 accumulation order differs from torch CPU and the
results are rounded to bf16, so: >= 99.9% bitwise, every element within 1 bf16 ulp of the larger magnitude or within
1e-6 x the tensor's absmax (cancellation-sized values), and rel-L2 <= 1e-4 (1-ulp rounding flips dominate it)."""
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import rope as R
from exl3_mlx import sparse as S

FIX = Path(__file__).resolve().parent.parent / "fixtures" / "attn"
PIN = Path(__file__).resolve().parent.parent / "docs" / "SPEC_PIN_dsv41-wide.sha256"
MAN = json.loads((FIX / "MANIFEST.json").read_text())
CFG = MAN["config"]


def npz(name):
    p = FIX / f"{name}.npz"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == MAN["cases"][name]
    return dict(np.load(p))


def bf16(a):
    return mx.array(a).view(mx.bfloat16)


def f32(a):
    return mx.array(a).view(mx.float32)


def as_np32(x):
    return np.array(x.astype(mx.float32), np.float32)


def test_fixtures_from_pinned_spec():
    pinned = {ln.split()[1]: ln.split()[0] for ln in PIN.read_text().splitlines() if ln.strip()}
    for f, sha in MAN["spec_sha256"].items():
        assert pinned[f] == sha, f


@pytest.mark.parametrize("comp", [False, True])
def test_rope_tables_bitwise(comp):
    c, s = R._cos_sin(R.rope_key(CFG, comp), 1 << 17)
    got = [hashlib.sha256(np.array(t.view(mx.int32)).tobytes()).hexdigest() for t in (c, s)]
    assert got == MAN[f"rope_table_sha256_{'c' if comp else 'u'}"]


def test_rope_apply_bitwise():
    d = npz("rope")
    xs = {"bf16": (bf16(d["x_bf16"]), mx.int16), "fp32": (f32(d["x_fp32"]), mx.int32)}
    n = 0
    for key, want in d.items():
        if not key.startswith("y_"):
            continue
        _, tag, start, comp, inv = key.split("_")
        x, iv = xs[tag]
        y = R.rope(x, CFG, start=int(start), compressed=bool(int(comp)), inverse=bool(int(inv)))
        got = np.array(y.view(iv))
        assert np.array_equal(got, want), f"{key}: {(got != want).sum()} differ"
        n += 1
    assert n == 32


def _bf16_close(got, want_bits):
    """Returns (bitwise fraction, n elements outside the ulp/absmax band, rel-L2)."""
    g = as_np32(got).astype(np.float64)
    w = np.array(bf16(want_bits).astype(mx.float32), np.float64)
    exact = float((np.array(got.view(mx.int16)) == want_bits).mean())
    mag = np.maximum(np.abs(g), np.abs(w))
    ulp = np.exp2(np.floor(np.log2(np.where(mag > 0, mag, 1.0))) - 7)
    outside = int((np.abs(g - w) > np.maximum(ulp, 1e-6 * np.abs(w).max())).sum())
    return exact, outside, float(np.linalg.norm(g - w) / np.linalg.norm(w))


@pytest.mark.parametrize("ws", [32, 128])
def test_core_forward_backward(ws):
    d = npz("core")
    q, win, comp = bf16(d["q"]), bf16(d["window"]), bf16(d["compressed"])
    sel, sink, cot = mx.array(d["selected"]), f32(d["sink"]), bf16(d["cot"])
    out = S.core_forward(q, win, comp, sel, sink, ws, 16)
    dq, dw = S.core_backward(cot, q, win, comp, sel, sink, ws, 16, need_window=True)
    for name, got in (("out", out), ("dq", dq), ("dwindow", dw)):
        exact, outside, rel = _bf16_close(got, d[f"{name}_{ws}"])
        assert exact >= 0.999 and outside == 0 and rel <= 1e-4, (name, exact, outside, rel)


def test_candidate_mask_and_select():
    d = npz("select")
    sc, vis, cand = f32(d["scores"]), mx.array(d["visible"]), mx.array(d["candidates"])
    bs = CFG["candidate_block_size"]
    assert np.array_equal(np.array(S.candidate_mask(cand, sc.shape[-1], bs)), d["mask"])
    for topk in (8, 64, 512):
        got = np.array(S.select_index_scores(sc, vis, topk=topk, block_size=bs, candidates=cand))
        assert np.array_equal(got, d[f"sel_cand_{topk}"]), topk
        got = np.array(S.select_index_scores(sc, vis, topk=topk, block_size=bs))
        assert np.array_equal(got, d[f"sel_nocand_{topk}"]), topk


@pytest.mark.parametrize("name", ["small", "real"])
def test_indexer_select_layer36(name):
    d = npz("indexer")
    cfg = dict(CFG, index_topk=int(d[f"{name}_topk"]))
    got = S.indexer_select(bf16(d[f"{name}_query"]), f32(d[f"{name}_weights"]), bf16(d[f"{name}_keys"]),
                           mx.array(d[f"{name}_candidates"]), cfg, 36)
    want = d[f"{name}_selected"]
    got = np.array(got)
    assert got.shape == want.shape
    flips = int((S.sort_selected(got) != S.sort_selected(want)).any(axis=-1).sum())
    assert flips == 0, f"{flips} query rows select a different set"
