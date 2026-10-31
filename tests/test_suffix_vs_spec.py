"""suffix.head_dense / chunked NLL vs the pinned spec (fixtures/head from tools/make_head_fixtures.py).
Head rows: the spec's matmul Hadamard runs in a different accumulation order, so bf16 rows must be >= 99.9% bitwise
and within 1 bf16 ulp. NLL sum: rel <= 1e-6 (bf16 logits, fp32 chunk sums). dhidden (bf16): >= 99.9% bitwise, all
within 1 ulp or 1e-6 x absmax, rel-L2 <= 1e-4."""
import hashlib
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import stq
from exl3_mlx.suffix import chunked_nll, chunked_nll_backward, head_dense

FIX = Path(__file__).resolve().parent.parent / "fixtures" / "head"
PIN = Path(__file__).resolve().parent.parent / "docs" / "SPEC_PIN_dsv41-wide.sha256"
MAN = json.loads((FIX / "MANIFEST.json").read_text())
PACK = Path(os.environ.get("KFORGE_PACK", os.path.expanduser(
    "~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw")))


def load(name):
    p = FIX / name
    assert hashlib.sha256(p.read_bytes()).hexdigest() == MAN["files"][name]
    return dict(np.load(p))


def band(got_bits, want_bits):
    g = mx.array(got_bits).view(mx.bfloat16).astype(mx.float32)
    w = mx.array(want_bits).view(mx.bfloat16).astype(mx.float32)
    g, w = np.array(g, np.float64), np.array(w, np.float64)
    mag = np.maximum(np.abs(g), np.abs(w))
    ulp = np.exp2(np.floor(np.log2(np.where(mag > 0, mag, 1.0))) - 7)
    outside = int((np.abs(g - w) > np.maximum(ulp, 1e-6 * np.abs(w).max())).sum())
    return float((got_bits == want_bits).mean()), outside, float(np.linalg.norm(g - w) / np.linalg.norm(w))


def test_fixtures_from_pinned_spec():
    pinned = {ln.split()[1]: ln.split()[0] for ln in PIN.read_text().splitlines() if ln.strip()}
    for f, sha in MAN["spec_sha256"].items():
        assert pinned[f] == sha, f


def test_head_rows():
    shard = PACK / "model-globals.safetensors"
    if not shard.exists():
        pytest.fail(f"{shard} missing (a missing pack is a failure, not a skip: R6)")
    dec = stq.quant_from_config(str(PACK / "config.json"), "trunk_quant")
    d = load("head_rows.npz")
    for lo, hi in MAN["ranges"]:
        got = np.array(head_dense(str(shard), dec, rows=(lo, hi)).view(mx.int16))
        exact, outside, rel = band(got, d[f"rows_{lo}_{hi}"])
        assert exact >= 0.999 and outside == 0, (lo, hi, exact, outside, rel)


def test_chunked_nll_forward_backward():
    d = load("nll.npz")
    hidden = mx.array(d["hidden"]).view(mx.bfloat16)
    weight = mx.array(d["weight"]).view(mx.bfloat16)
    t = d["targets"]
    n = hidden.shape[0]
    nll = chunked_nll(hidden, weight, t, chunk=32)
    assert abs(nll - float(d["nll"])) / abs(float(d["nll"])) <= 1e-6
    dh = chunked_nll_backward(hidden, weight, t, float(np.float32(1.0 / n)), chunk=32)
    exact, outside, rel = band(np.array(dh.view(mx.int16)), d["dhidden"])
    assert exact >= 0.999 and outside == 0 and rel <= 1e-4, (exact, outside, rel)
