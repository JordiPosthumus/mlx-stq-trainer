"""M1b exact gate: the prefix builder's rope R0 tables are byte-identical to the spec's (dsv41/attention.py
rope_cos_sin) for both regimes (ratio-0 layers: rope_theta; compressed layers: compress_rope_theta + YaRN ramp),
positions 0..16383; planted fp32-angle and missing-ramp defects are red."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from exl3_mlx.prefix import engram_rows, rope_r0  # noqa: E402

SPEC = Path(os.environ.get("DSV41_SPEC", "~/experiments/dsv41-wide")).expanduser()
PACK = Path(os.environ.get("STQ_PACK", "~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw")).expanduser()
N = 16384


def _spec():
    try:
        sys.path.insert(0, str(SPEC))
        import torch  # noqa: F401
        from dsv41 import attention
        return attention
    except Exception as exc:
        pytest.skip(f"spec not importable here: {exc!r}")


@pytest.mark.parametrize("compressed", [False, True])
def test_rope_table_bytes_equal_spec(compressed):
    if not (PACK / "config.json").exists():
        pytest.skip("no pack config")
    import torch
    att = _spec()
    config = engram_rows.text_config(PACK)
    c, s = rope_r0.cos_sin_table(config, N, compressed=compressed)
    tc, ts = att.rope_cos_sin(config, torch.arange(N), compressed=compressed)
    tc, ts = tc.numpy(), ts.numpy()
    diff_c = int((c.view(np.uint32) != tc.view(np.uint32)).sum())
    diff_s = int((s.view(np.uint32) != ts.view(np.uint32)).sum())
    assert diff_c == 0 and diff_s == 0, f"cos {diff_c} / sin {diff_s} elements differ from the spec table"


def test_planted_rope_defects_are_red():
    if not (PACK / "config.json").exists():
        pytest.skip("no pack config")
    config = engram_rows.text_config(PACK)
    c, _ = rope_r0.cos_sin_table(config, N, compressed=True)
    key = rope_r0.rope_key(config, True)
    f32 = rope_r0.frequencies_f64(*key).astype(np.float32)
    fp32_angles = np.cos(np.arange(N, dtype=np.float32)[:, None] * f32[None, :]).astype(np.float32)
    assert (fp32_angles.view(np.uint32) != c.view(np.uint32)).any()  # upstream fp32-angle path differs
    no_ramp = rope_r0.frequencies_f64(key[0], key[1], None)
    assert not np.array_equal(no_ramp, rope_r0.frequencies_f64(*key))  # missing YaRN ramp differs


def test_rope_table_matches_spec_golden_on_this_host():
    """Host-portable form (no torch needed): sha256 of this host's numpy table == the spec table's golden sha."""
    import hashlib
    import json
    if not (PACK / "config.json").exists():
        pytest.skip("no pack config")
    golden = json.loads((Path(__file__).parent / "fixtures" / "rope_r0_golden.json").read_text())
    config = engram_rows.text_config(PACK)
    for name, comp in (("ratio0", False), ("compressed", True)):
        c, s = rope_r0.cos_sin_table(config, golden[name]["n"], compressed=comp)
        assert hashlib.sha256(c.tobytes()).hexdigest() == golden[name]["cos_sha256"], name
        assert hashlib.sha256(s.tobytes()).hexdigest() == golden[name]["sin_sha256"], name
