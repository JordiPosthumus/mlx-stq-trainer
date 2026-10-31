"""M1b exact gates on all 112 real 3090 entries (sweep36): kv3 == f(S), kv2 stored empty, receipt shapes and
dtypes, producer field. Read-only on the cache copy; skips when it is absent."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from exl3_mlx.prefix import exact  # noqa: E402

CACHE = Path(os.environ.get("SWEEP36", "~/experiments/mlx-stq-trainer-cache/prefix-stq-sweep36")).expanduser()


def _entries():
    if not CACHE.exists():
        pytest.skip(f"missing {CACHE}")
    return [d for d in sorted(CACHE.iterdir()) if (d / "entry.json").exists()]


def test_kv3_is_a_pure_function_of_S_on_all_112_entries():
    from safetensors import safe_open
    entries = _entries()
    assert len(entries) == 112
    lengths = []
    for d in entries:
        with safe_open(str(d / "state.safetensors"), framework="numpy") as f:
            kv3 = f.get_tensor("kv3")
        S = kv3.shape[1]
        lengths.append(S)
        assert np.array_equal(kv3, exact.kv3_expected(S)), d.name
    assert min(lengths) < 2000 and max(lengths) > 7000  # the real 1490-7030 range is covered


def test_receipts_kv2_empty_shapes_dtypes_producer():
    for d in _entries():
        e = json.loads((d / "entry.json").read_text())
        assert e["producer"] == "dsv41-cuda" and e["boundary"] == 36
        S = e["key"]["shape"][1]
        want = exact.receipt_shapes(S)
        assert set(e["tensors"]) == set(want)
        for name, (dtype, shape) in want.items():
            assert e["tensors"][name]["dtype"] == dtype and e["tensors"][name]["shape"] == shape, (d.name, name)


def test_planted_kv3_defects_are_red():
    S = 1537
    good = exact.kv3_expected(S)
    off_by_one = good.copy()
    t = 799  # a query in the middle of block 99: its next block must stay clear
    off_by_one[0, t, (t // 8 + 1) // 8] |= np.uint8(1 << ((t // 8 + 1) % 8))  # a future block leaks in
    assert not np.array_equal(good, off_by_one)
    msb_first = np.packbits(np.unpackbits(good, axis=-1, bitorder="little"), axis=-1, bitorder="big")
    assert not np.array_equal(good, msb_first)
