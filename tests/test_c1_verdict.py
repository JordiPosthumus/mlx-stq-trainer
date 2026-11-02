"""PLAN_C1 v2 G10: c1_offline_verdict.evaluate, one test per decision row and per precedence edge; None handling;
health(); task_m / paired sign-flip; and G9's 8-significant-digit comparator."""
import importlib.util
import json
import math
from pathlib import Path

import pytest

TREE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("c1v", TREE / "tools" / "c1_offline_verdict.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)


def base(**over):
    """A passing-everything input set that lands on row 7 (1' FALSE, 2' FALSE)."""
    x = dict(health_a1=True, health_c1=True, upd_a1=0.6, upd_a1_suite=0.6, bstep1_a1=1.0,
             D_a1=0.010, P_a1=0.012, N_a1=0.002, Down_c1=0.020, p_ho_c1=0.5, p_ho_a1=0.6, Dho_a1=0.0001,
             Dho_c1=-0.0005, D_a=0.011824, p_paired_train=0.4)
    x.update(over)
    return x


def row(**over):
    return V.evaluate(base(**over))["row"]


def test_row7_default():
    assert row() == 7


def test_row8_and_row9():
    assert row(D_a1=0.02, p_paired_train=0.05) == 8
    assert row(D_a1=0.02, p_paired_train=0.5) == 9
    assert row(D_a1=0.011824) == 7  # D(A') <= D(A) is FALSE (tie)


def test_row6_heldout_positive_any_1prime():
    for d in (0.005, 0.02):
        assert row(p_ho_a1=0.05, Dho_a1=0.001, D_a1=d) == 6


def test_2prime_needs_d_above_c():
    assert row(p_ho_a1=0.05, Dho_a1=-0.001, Dho_c1=0.0) == 7


def test_row5_v4b_beats_2prime():
    assert row(p_ho_c1=0.08, p_ho_a1=0.01, Dho_a1=0.01) == 5


def test_row4_ud_beats_v4b():
    assert row(D_a1=0.001, P_a1=0.002, N_a1=0.001, p_ho_c1=0.01) == 4
    assert row(Down_c1=0.0115) == 4  # C' own-label < 0.011559
    assert row(Down_c1=0.011559) == 7  # boundary: not < threshold


def test_row3_ws_beats_ud():
    assert row(D_a1=-0.005, P_a1=0.0, N_a1=0.0) == 3
    assert row(Down_c1=0.0) == 3
    assert row(Down_c1=-0.001) == 3  # also UD-true; WS first


def test_row2_update_path():
    assert row(upd_a1=1.3, upd_a1_suite=0.6) == 2  # x2.17
    assert row(upd_a1=0.29, upd_a1_suite=0.6) == 2
    assert row(upd_a1=1.2, upd_a1_suite=0.6) == 7  # exactly x2 passes
    assert row(bstep1_a1=0.49) == 2 and row(bstep1_a1=1.51) == 2 and row(bstep1_a1=1.5) == 7
    assert row(bstep1_a1=None) == 2 and row(upd_a1=float("nan")) == 2


def test_row1_health_first():
    assert row(health_a1=False, D_a1=-1.0) == 1
    assert row(health_c1=None) == 1
    assert row(health_a1=True, health_c1=False, upd_a1=99) == 1


@pytest.mark.parametrize("missing,expect", [("D_a1", "UNDECIDABLE"), ("Down_c1", "UNDECIDABLE"), ("P_a1", "UNDECIDABLE"),
                                            ("p_ho_c1", "UNDECIDABLE"), ("p_ho_a1", "UNDECIDABLE"),
                                            ("Dho_c1", "UNDECIDABLE"), ("D_a", "UNDECIDABLE")])
def test_none_inputs_are_undecidable(missing, expect):
    assert row(**{missing: None}) == expect
    assert row(**{missing: float("nan")}) == expect


def test_paired_p_none_only_matters_when_d_above_a():
    assert row(p_paired_train=None) == 7  # 1' FALSE does not need p
    assert row(D_a1=0.02, p_paired_train=None) == "UNDECIDABLE"


def _run(**over):
    log = [{"event": "step", "step": 1, "c_pos_mean": 0.0, "c_neg_mean": 0.0},
           {"event": "eval", "guard_tripped": None}, {"event": "done", "stop": None}]
    off = {"train_true": {"D": 0.01, "P": 0.01, "N": 0.0}, "heldout": {"D": 0.0, "p_signflip": 0.5},
           "train_labels": {"D": 0.02}}
    r = {"offline": off, "log": log, "infra_stop": False}
    r.update(over)
    return r


def test_health():
    assert V.health(_run()) is True
    assert V.health(_run(infra_stop=True)) is False
    assert V.health(None) is None and V.health(_run(offline=None)) is None
    bad = _run()
    bad["log"][0]["c_pos_mean"] = 1e-9
    assert V.health(bad) is False
    g = _run()
    g["log"][1]["guard_tripped"] = "all15"
    assert V.health(g) is False
    s = _run()
    s["log"][2]["stop"] = "divergence"
    assert V.health(s) is False
    n = _run()
    n["offline"]["heldout"]["D"] = float("nan")
    assert V.health(n) is False


def test_task_m_and_paired_p():
    rows = [{"task": "a", "role": "pos", "c": 0.2}, {"task": "a", "role": "neg", "c": 0.0},
            {"task": "a", "role": "neg", "c": 0.1}, {"task": "b", "role": "pos", "c": 0.0},
            {"task": "b", "role": "neg", "c": 0.3}]
    m = V.task_m(rows)
    assert math.isclose(m["a"], 0.15) and math.isclose(m["b"], -0.3)
    p, n = V.paired_p({"a": 1.0, "b": 2.0}, {"a": 0.0, "b": 0.0})
    assert n == 2 and p == 0.25  # both positive: only the identity sign pattern of 4 is >= observed
    assert V.paired_p({"a": 1.0}, {"b": 0.0})[0] is None


def test_g9_sig8():
    spec2 = importlib.util.spec_from_file_location("g9", TREE / "tools" / "c1_reproduce_0b_offline.py")
    G9 = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(G9)
    assert G9.sig8(0.011824465766393972, 0.011824466)
    assert not G9.sig8(0.0118245, 0.011824466)


# ------------------------------------------------------------------ PLAN_C1_DOSE v2 table
def dose(**over):
    x = base(cal_stop=False, stab_a2=True, stab_c2=True, s4_ratio=1.0)
    x.update(over)
    return V.evaluate_dose(x)["row"]


def test_dose_default_row7():
    assert dose() == 7


def test_dose_row0_first():
    assert dose(cal_stop=True, health_a1=False) == 0
    assert dose(cal_stop=None) == "UNDECIDABLE"


def test_dose_order_health_update_stability_s4():
    assert dose(health_a1=False, stab_a2=False) == 1
    assert dose(bstep1_a1=2.0, stab_a2=False) == 2
    assert dose(stab_c2=False, s4_ratio=5.0) == "2b"
    assert dose(s4_ratio=0.49, D_a1=-1.0) == "2c" and dose(s4_ratio=2.01) == "2c"
    assert dose(s4_ratio=0.5) == 7 and dose(s4_ratio=2.0) == 7
    assert dose(stab_a2=None) == "UNDECIDABLE" and dose(s4_ratio=None) == "UNDECIDABLE"


def test_dose_ws_then_ud_contradiction():
    assert dose(D_a1=-0.006) == 3
    assert dose(D_a1=0.001, P_a1=0.001, N_a1=0.0) == 4  # v2.1: UD with S4 passing -> row #4
    assert dose(Down_c1=0.01) == 4
    assert dose(Down_c1=None) == "UNDECIDABLE"


def test_dose_v4b_2prime_1prime():
    assert dose(p_ho_c1=0.05) == 5
    assert dose(p_ho_a1=0.05, Dho_a1=0.01) == 6
    assert dose(D_a1=0.02, p_paired_train=0.01) == 8 and dose(D_a1=0.02, p_paired_train=0.5) == 9


def _slog(lr=1e-3, n=14, grads=None, clip=None, bf=None, bm=None):
    out = []
    for t in range(1, n + 1):
        out.append({"event": "step", "step": t, "loss": 0.01, "grad_norm": (grads or {}).get(t, 1.0),
                    "clip_fired": t in (clip or ()), "b_numel": {"k": 100},
                    "b_fro": {"k": (bf or {}).get(t, 2.0 * t * lr * 10)}, "b_maxabs": {"k": (bm or {}).get(t, t * lr)}})
    return out


def test_stability_rules():
    assert V.stability(_slog(), 1e-3)[0] is True
    assert V.stability(_slog(grads={5: 21.0}), 1e-3)[0] is False
    assert V.stability(_slog(grads={1: float("nan")}), 1e-3)[0] is False
    assert V.stability(_slog(grads={1: float("inf"), 2: float("nan")}, n=3), 1e-3)[0] is False
    assert V.stability(_slog(clip=set(range(1, 9))), 1e-3)[0] is False and V.stability(_slog(clip=set(range(1, 8))), 1e-3)[0]
    assert V.stability(_slog(bf={3: 3 * 3 * 1e-3 * 10 * 1.01}), 1e-3)[0] is False
    assert V.stability(_slog(bm={4: 3 * 4 * 1e-3 * 1.01}), 1e-3)[0] is False
    assert V.stability([], 1e-3)[0] is None


def _off(tmp, name, tr, ho):
    d = tmp / name
    d.mkdir()
    (d / "offline.json").write_text(json.dumps({"train_rows": [{"c": c} for c in tr], "heldout_rows": [{"c": c} for c in ho]}))
    return d


def test_dose2_s4_denominators_pinned_and_train_identity(tmp_path, monkeypatch):
    import hashlib
    A = _off(tmp_path, "A", [0.01, -0.03], [0.02, -0.02])
    C = _off(tmp_path, "C", [0.04, 0.0], [0.0])
    shas = {k: hashlib.sha256((d / "offline.json").read_bytes()).hexdigest() for k, d in (("A", A), ("C", C))}
    monkeypatch.setattr(V, "DOSE2_DENOM_SHA", shas)
    a1 = {"train_rows": [{"c": 0.02}, {"c": -0.02}], "heldout_rows": [{"c": 0.01}, {"c": 0.01}]}
    c1 = {"train_rows": [{"c": 0.03}, {"c": -0.01}]}
    rho = V.absc(a1["train_rows"]) / V.absc([{"c": 0.01}, {"c": -0.03}])
    s4 = V.dose2_s4(a1, c1, A, C, {"rho14": rho})
    assert s4["train"] == rho and math.isclose(s4["heldout"], 0.5) and math.isclose(s4["c_own"], 1.0)
    with pytest.raises(SystemExit, match="identical"):
        V.dose2_s4(a1, c1, A, C, {"rho14": rho * (1 + 1e-12)})
    monkeypatch.setattr(V, "DOSE2_DENOM_SHA", dict(shas, C="0" * 64))
    with pytest.raises(SystemExit, match="denominator C"):
        V.dose2_s4(a1, c1, A, C, {"rho14": rho})


def test_stability_reads_the_calibration_log_not_the_eval_dir(tmp_path):
    """DOSE2 bug (c1d2-verdict.json UNDECIDABLE): A''' stability was read from the eval dir (no steps) -> None."""
    cal, ev, c1 = tmp_path / "cal", tmp_path / "ev", tmp_path / "c1"
    for d in (cal, ev, c1):
        d.mkdir()
    (cal / "log.jsonl").write_text("\n".join(json.dumps(e) for e in _slog()) + "\n")
    (c1 / "log.jsonl").write_text("\n".join(json.dumps(e) for e in _slog()) + "\n")
    (ev / "log.jsonl").write_text(json.dumps({"event": "offline_read", "step": 14}) + "\n")
    (sa, _), (sc, _) = V.stability_inputs(ev, cal, c1, 1e-3)
    assert sa is True and sc is True
    assert V.stability(V.read_log(ev), 1e-3)[0] is None  # the old input: no steps -> None
