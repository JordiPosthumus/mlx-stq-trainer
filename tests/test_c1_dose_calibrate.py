"""PLAN_C1_DOSE v2 3 / B2: the lr chooser (pure; fake measure functions)."""
import importlib.util
import math
from pathlib import Path

TREE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("cal", TREE / "tools" / "c1_dose_calibrate.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def table(d):
    calls = []

    def m(lr):
        calls.append(lr)
        for k, v in d.items():
            if not isinstance(k, str) and math.isclose(k, lr, rel_tol=1e-9):
                return v
        return d.get("interp")
    return m, calls


def test_smallest_lr_in_band():
    m, calls = table({1e-4: 0.2, 2e-4: 0.5, 4e-4: 0.8, 8e-4: 1.0})
    r = C.choose(m)
    assert r["decision"] == "LR" and r["lr"] == 4e-4 and calls == [1e-4, 2e-4, 4e-4]  # stops at the first hit


def test_first_point_above_band_stops():
    m, calls = table({1e-4: 1.3})
    r = C.choose(m)
    assert r["decision"] == "STOP" and "does not capture" in r["reason"] and calls == [1e-4]


def test_first_point_in_band_is_chosen():
    m, _ = table({1e-4: 1.1})
    assert C.choose(m)["lr"] == 1e-4


def test_non_monotone_stops_before_selection():
    m, calls = table({1e-4: 0.3, 2e-4: 0.25, 4e-4: 0.9})
    r = C.choose(m)
    assert r["decision"] == "STOP" and "non-monotone" in r["reason"] and calls == [1e-4, 2e-4]


def test_bracket_interpolates_and_measures_once():
    m, calls = table({1e-4: 0.2, 2e-4: 0.5, 4e-4: 1.5, "interp": 1.0})
    r = C.choose(m)
    t = (1 - 0.5) / (1.5 - 0.5)
    want = 2e-4 * (4e-4 / 2e-4) ** t
    assert r["decision"] == "LR" and math.isclose(r["lr"], want) and len(calls) == 4
    assert r["points"][-1]["kind"] == "interpolated"


def test_bracket_interpolation_out_of_band_stops():
    m, _ = table({1e-4: 0.2, 2e-4: 0.5, 4e-4: 1.5, "interp": 1.3})
    assert C.choose(m)["decision"] == "STOP"


def test_ceiling_stops():
    m, calls = table({lr: 0.1 + 0.05 * i for i, lr in enumerate(C.GRID)})
    r = C.choose(m)
    assert r["decision"] == "STOP" and "cannot reach" in r["reason"] and len(calls) == 6


def test_failed_point_stops():
    m, _ = table({1e-4: 0.3, 2e-4: None})
    assert C.choose(m)["decision"] == "STOP"


def test_points_logged_before_the_next_runs():
    seen = []
    m, _ = table({1e-4: 0.2, 2e-4: 0.9})
    C.choose(m, on_point=lambda p, pts: seen.append(len(pts)))
    assert seen == [1, 2]
