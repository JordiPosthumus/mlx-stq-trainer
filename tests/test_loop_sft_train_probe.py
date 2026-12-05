"""tools/loop_sft_train.py probe_rows: an even spread over the (source-stratified) val list, deterministic; val_due:
the full validation also runs at the last step."""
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


def test_full_validation_also_runs_at_the_last_step():
    import loop_sft_train as M
    # a 60-step run with the default --val-every 100 used to log no trained validation at all
    assert [s for s in range(1, 61) if M.val_due(s, 100, 60)] == [60]
    assert [s for s in range(1, 251) if M.val_due(s, 100, 250)] == [100, 200, 250]
    assert [s for s in range(1, 301) if M.val_due(s, 100, 300)] == [100, 200, 300]  # no second val at a multiple

