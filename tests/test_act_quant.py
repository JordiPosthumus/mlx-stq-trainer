"""act_quant vs the spec's torch path (fixtures/act_quant from tools/make_act_quant_fixtures.py at docs/SPEC_PIN):
bitwise equality of the forward round trip (signed zeros included) for fp8 / fp4 / fp4_e8m0 on fp32 and bf16 inputs;
identity (straight-through) backward."""
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx.act_quant import fake_quant, quantize_activation

FIX = Path(__file__).resolve().parent.parent / "fixtures" / "act_quant"
PIN = Path(__file__).resolve().parent.parent / "docs" / "SPEC_PIN_dsv41-wide.sha256"
MAN = json.loads((FIX / "MANIFEST.json").read_text())
VIEW = {"fp32": (np.int32, mx.int32, mx.float32), "bf16": (np.int16, mx.int16, mx.bfloat16)}


def test_fixtures_are_from_the_pinned_spec():
    pinned = {ln.split()[1]: ln.split()[0] for ln in PIN.read_text().splitlines() if ln.strip()}
    assert MAN["spec_file_sha256"] == pinned["act_quant.py"]


def _run(case, device):
    kind, tag = case.rsplit("_", 1)
    npv, mxv, dt = VIEW[tag]
    xin = np.load(FIX / f"{case}_in.npy")
    want = np.load(FIX / f"{case}_out.npy")
    assert hashlib.sha256(want.tobytes()).hexdigest() == MAN["cases"][case]["out_sha256"]
    with mx.stream(device):
        got = np.array(fake_quant(mx.array(xin).view(dt), kind).view(mxv)).astype(npv)
    as_f32 = (lambda b: b.view(np.float32)) if tag == "fp32" else (
        lambda b: (b.astype(np.int32).astype(np.uint32) << 16).view(np.float32))
    return as_f32(xin), as_f32(want), as_f32(got), got != want


@pytest.mark.parametrize("case", sorted(MAN["cases"]))
def test_forward_bitwise_cpu_stream(case):
    _, _, _, bad = _run(case, mx.cpu)
    assert not bad.any(), f"{bad.sum()} values differ; rows {np.unique(np.nonzero(bad)[0])[:8]}"


@pytest.mark.parametrize("case", sorted(MAN["cases"]))
def test_forward_bitwise_gpu(case):
    """Bitwise wherever the input element is normal or zero. Subnormal input elements (Metal FTZ) may differ only in
    the sign of a zero or by a value of magnitude <= 2^-126."""
    x, want, got, bad = _run(case, mx.gpu)
    sub = (x != 0) & (np.abs(x) < 2.0 ** -126)
    assert not (bad & ~sub).any(), f"{(bad & ~sub).sum()} values with normal/zero inputs differ"
    tiny = 2.0 ** -126
    assert (np.abs(want[bad]) <= tiny).all() and (np.abs(got[bad]) <= tiny).all()
    assert sub.sum() > 0 or not bad.any()


@pytest.mark.parametrize("kind", ["fp8", "fp4", "fp4_e8m0"])
def test_straight_through_backward(kind):
    x = mx.random.normal((8, 64))
    cot = mx.random.normal((8, 64))
    _, (g,) = mx.vjp(lambda t: quantize_activation(t, kind), [x], [cot])
    assert mx.array_equal(g, cot)
