"""tools/loop_sft_train.py probe_rows: an even spread over the (source-stratified) val list, deterministic."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def test_probe_rows_spread_over_the_val_list():
    import loop_sft_train as M
    val = [{"i": i} for i in range(32)]
    assert [r["i"] for r in M.probe_rows(val, 8)] == [0, 4, 8, 12, 16, 20, 24, 28]
    assert M.probe_rows(val, 0) == [] and M.probe_rows([], 8) == []
    assert len(M.probe_rows(val[:5], 8)) == 5
