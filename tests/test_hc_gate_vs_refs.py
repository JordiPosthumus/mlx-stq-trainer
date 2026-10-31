"""N2g: src/exl3_mlx/hc.py + gate.py against the parity references (independent PyTorch spec outputs, CPU fp32 with
the spec's bf16 boundaries), rows A/B, layers 36-39. Bars = the single table (tools/mac_trainer_parity/README.md,
spec tier): fp32 intermediates rel-L2 <= 1e-5; bf16-stored outputs >= 99.9% within 1 bf16 ulp and rel-L2 <= 2e-3;
route indices exact. Runs on CPU (adapted from tools/mac_trainer_review_checks/hc_vs_refs.py).
Paths: KFORGE_PACK (default the Studio's pack), KFORGE_REFS (default kforge/tools/mac_trainer_parity/refs)."""
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx.gate import DeepSeekGate
from exl3_mlx.hc import HyperConnection, hc_post, hc_pre, rms_norm
from exl3_mlx.stq import read_tensor

PACK = Path(os.environ.get("KFORGE_PACK", os.path.expanduser(
    "~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw")))
REFS = Path(os.environ.get("KFORGE_REFS", os.path.expanduser(
    "~/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge/tools/mac_trainer_parity/refs")))
ROWS = ["ref-default-A_S256", "ref-default-B_S512"]  # row C has no per-op captures (layer outputs + grads only: P1.3)


def _np(x):
    return np.asarray(x.astype(mx.float32), np.float64)


def rel(a, b):
    a, b = _np(a), _np(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def within_1ulp_bf16(a, b):
    a, b = _np(a), _np(b)
    ulp = np.exp2(np.floor(np.log2(np.maximum(np.abs(b), 1e-38))) - 7)
    return float(np.mean(np.abs(a - b) <= ulp))


def check_bf16(a, b):
    return within_1ulp_bf16(a, b) >= 0.999 and rel(a, b) <= 2e-3


@pytest.mark.parametrize("row", ROWS)
def test_hc_gate_match_refs(row):
    f = REFS / f"{row}.safetensors"
    if not f.exists() or not (PACK / "model-trunk-36.safetensors").exists():
        pytest.fail(f"refs or pack missing ({f}, {PACK})")
    with mx.stream(mx.cpu):
        r = mx.load(str(f))
        h, pre = r["in.h"][0], r["in.pre"][0]
        for L in (36, 37, 38, 39):
            ts = str(PACK / f"model-trunk-{L}.safetensors")
            get = lambda n: read_tensor(ts, f"layers.{L}.{n}")
            p = f"L{L}."
            hca = HyperConnection(get("hc_attn_fn"), get("hc_attn_scale"), get("hc_attn_base"))
            hcf = HyperConnection(get("hc_ffn_fn"), get("hc_ffn_scale"), get("hc_ffn_base"))
            gate = DeepSeekGate(get("ffn.gate.weight"), get("ffn.gate.bias"))
            ap, po, co = hca(h)
            for name, mine in (("attn_hc_pre", ap), ("attn_hc_post", po), ("attn_hc_comb", co)):
                assert rel(mine, r[p + name][0]) <= 1e-5, (L, name, rel(mine, r[p + name][0]))
            ai = rms_norm(hc_pre(h, pre), get("attn_norm.weight"))
            assert check_bf16(ai, r[p + "attn_in"][0]), (L, "attn_in", within_1ulp_bf16(ai, r[p + "attn_in"][0]))
            hm = hc_post(r[p + "attn_value"][0], h, r[p + "attn_hc_post"][0], r[p + "attn_hc_comb"][0])
            assert check_bf16(hm, r[p + "h_mid"][0]), (L, "h_mid")
            hmid = r[p + "h_mid"][0]
            fp, fpo, fco = hcf(hmid)
            for name, mine in (("ffn_hc_pre", fp), ("ffn_hc_post", fpo), ("ffn_hc_comb", fco)):
                assert rel(mine, r[p + name][0]) <= 1e-5, (L, name)
            fi = rms_norm(hc_pre(hmid, r[p + "attn_hc_pre"][0]), get("ffn_norm.weight"))
            assert check_bf16(fi, r[p + "ffn_in"][0]), (L, "ffn_in")
            sc = gate.scores(r[p + "ffn_in"][0])
            idx = gate.select(sc)
            assert np.array_equal(np.asarray(idx), np.asarray(r[p + "route_indices"]).reshape(-1, 6)), (L, "route idx")
            w = gate.combine(sc, idx)
            assert rel(w, r[p + "route_weights"].reshape(-1, 6)) <= 1e-5, (L, "route_w")
            ho = hc_post(r[p + "moe_out"][0], hmid, r[p + "ffn_hc_post"][0], r[p + "ffn_hc_comb"][0])
            assert check_bf16(ho, r[p + "h_out"][0]), (L, "h_out")
            h, pre = r[p + "h_out"][0], r[p + "pre_out"][0]
