"""PLAN_C1_DOSE2 v2 B2 chooser rules (pure; fake measures)."""
import importlib.util
import math
from pathlib import Path

TREE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("cal2", TREE / "tools" / "c1_dose2_calibrate.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)


def M(table, interp=None):
    calls = []

    def m(lr):
        calls.append(lr)
        for k, v in table.items():
            if math.isclose(k, lr, rel_tol=1e-9):
                return {"rho14": v[0], "admissible": v[1]}
        return {"rho14": interp[0], "admissible": interp[1]}
    return m, calls


def test_always_runs_three_then_smallest_admissible_in_band():
    m, calls = M({3e-4: (0.6, True), 4.5e-4: (0.9, True), 6e-4: (1.1, True)})
    r = C.choose(m)
    assert r["decision"] == "LR" and r["lr"] == 4.5e-4 and calls == [3e-4, 4.5e-4, 6e-4]


def test_ceiling_only_when_6e4_below_band():
    m, calls = M({3e-4: (0.3, True), 4.5e-4: (0.5, True), 6e-4: (0.6, True), 8e-4: (0.8, True)})
    r = C.choose(m)
    assert calls[-1] == 8e-4 and r["lr"] == 8e-4
    m, calls = M({3e-4: (0.3, True), 4.5e-4: (0.5, True), 6e-4: (0.7, True), 8e-4: (0.74, True)})
    r = C.choose(m)
    assert r["decision"] == "STOP" and "ceiling" in r["reason"]


def test_non_monotone_over_every_finite_point():
    m, _ = M({3e-4: (0.8, True), 4.5e-4: (1.0, False), 6e-4: (0.9, True)})
    assert "non-monotone" in C.choose(m)["reason"]


def test_first_point_above_band_stops():
    m, _ = M({3e-4: (1.3, True), 4.5e-4: (1.5, True), 6e-4: (1.7, True)})
    assert "badly off" in C.choose(m)["reason"]


def test_inadmissible_below_candidate_stops():
    m, _ = M({3e-4: (0.5, False), 4.5e-4: (0.9, True), 6e-4: (1.1, True)})
    r = C.choose(m)
    assert r["decision"] == "STOP" and "at or below the candidate" in r["reason"]


def test_inadmissible_in_band_skipped_for_next_admissible():
    m, _ = M({3e-4: (0.6, True), 4.5e-4: (0.9, False), 6e-4: (1.1, True)})
    r = C.choose(m)
    assert r["decision"] == "STOP"  # 4.5e-4 inadmissible lies below the candidate 6e-4


def test_bracket_interpolates_log_log():
    m, calls = M({3e-4: (0.6, True), 4.5e-4: (0.7, True), 6e-4: (1.4, True)}, interp=(1.0, True))
    r = C.choose(m)
    t = (0 - math.log(0.7)) / (math.log(1.4) - math.log(0.7))
    want = 4.5e-4 * (6e-4 / 4.5e-4) ** t
    assert r["decision"] == "LR" and math.isclose(r["lr"], want) and r["points"][-1]["kind"] == "interpolated"
    assert len(calls) == 4


def test_bracket_upper_inadmissible_stops():
    m, _ = M({3e-4: (0.6, True), 4.5e-4: (0.7, True), 6e-4: (1.4, False)})
    assert "upper end" in C.choose(m)["reason"]


def test_bracket_interpolation_fails_stops():
    m, _ = M({3e-4: (0.6, True), 4.5e-4: (0.7, True), 6e-4: (1.4, True)}, interp=(1.0, False))
    assert C.choose(m)["decision"] == "STOP"


def test_all_reaching_band_inadmissible_stops():
    m, _ = M({3e-4: (0.5, True), 4.5e-4: (0.6, True), 6e-4: (0.8, False)})
    r = C.choose(m)
    assert r["decision"] == "STOP"


def test_nonfinite_point_is_inadmissible():
    m, _ = M({3e-4: (float("nan"), True), 4.5e-4: (0.9, True), 6e-4: (1.1, True)})
    r = C.choose(m)
    assert r["decision"] == "STOP" and r["points"][0]["admissible"] is False
