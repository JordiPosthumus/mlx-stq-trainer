"""tools/select_experts.py (REVIEW_CAPACITY_RUN S4): per-layer counts, caps, the matched-count random control, the
overlap / coverage report, determinism. CPU, instant."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

TREE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("select_experts", TREE / "tools" / "select_experts.py")
SE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SE)


def _mass(n_exp=64, layers=(36, 37, 38, 39), seed=0, conc=(0.5, 1.0, 2.0, 4.0)):
    g = np.random.default_rng(seed)
    return {str(L): {"code": (g.pareto(c, n_exp) + 1e-3).tolist(), "all": g.random(n_exp).tolist()}
            for L, c in zip(layers, conc)}


def test_cum_respects_caps_and_differs_per_layer():
    mass = _mass()
    sel = SE.select(mass, "cum", target=0.5, min_frac=0.05, max_frac=0.25)
    for L, ids in sel.items():
        assert 4 <= len(ids) <= 16  # ceil(0.05*64) .. floor(0.25*64)
        m = np.asarray(mass[L]["code"])
        assert set(ids) == set(np.argsort(-m, kind="stable")[:len(ids)].tolist())  # the top ones
    assert len({len(v) for v in sel.values()}) > 1  # concentration differs -> per-layer counts differ


def test_topn_and_random_use_per_layer_counts_from_a_selection():
    mass = _mass()
    base = SE.select(mass, "cum", target=0.6, max_frac=0.25)
    counts = {L: len(v) for L, v in base.items()}
    rnd = SE.select(mass, "random", counts=counts)
    top = SE.select(mass, "topn", counts=counts)
    assert {L: len(v) for L, v in rnd.items()} == counts == {L: len(v) for L, v in top.items()}
    assert rnd == SE.select(mass, "random", counts=counts)  # seeded, deterministic
    assert rnd != SE.select(mass, "random", counts=counts, seed=1)


def test_counts_from_missing_layer_and_bad_count_refused():
    mass = _mass()
    with pytest.raises(ValueError):
        SE.select(mass, "random", counts={"36": 3})
    with pytest.raises(ValueError):
        SE.select(mass, "random", counts={L: 999 for L in mass})


def test_cli_report_overlap_and_coverage(tmp_path):
    mass = _mass()
    (tmp_path / "gm.json").write_text(json.dumps(mass))
    SE.main([str(tmp_path / "gm.json"), str(tmp_path / "sel.json"), "--mode", "topn", "--n", "10",
             "--report", str(tmp_path / "rep_sel.json")])
    SE.main([str(tmp_path / "gm.json"), str(tmp_path / "rnd.json"), "--mode", "random", "--counts-from",
             str(tmp_path / "sel.json"), "--report", str(tmp_path / "rep_rnd.json")])
    sel, rnd = json.loads((tmp_path / "sel.json").read_text()), json.loads((tmp_path / "rnd.json").read_text())
    rep = json.loads((tmp_path / "rep_rnd.json").read_text())
    for L in mass:
        r = rep["layers"][L]
        assert r["experts"] == 10 and r["compare_experts"] == 10
        assert r["overlap_with_compare"] == len(set(sel[L]) & set(rnd[L]))
        m = np.asarray(mass[L]["code"])
        assert abs(r["code_mass_covered"] - m[rnd[L]].sum() / m.sum()) < 1e-12
        assert r["compare_code_mass_covered"] >= r["code_mass_covered"]  # top-10 covers at least as much as random
    import hashlib
    assert rep["selection_sha256"] == hashlib.sha256((tmp_path / "rnd.json").read_bytes()).hexdigest()


def test_cum_with_counts_from_refused(tmp_path):
    (tmp_path / "gm.json").write_text(json.dumps(_mass()))
    (tmp_path / "s.json").write_text(json.dumps({L: [0, 1] for L in _mass()}))
    with pytest.raises(SystemExit):
        SE.main([str(tmp_path / "gm.json"), str(tmp_path / "o.json"), "--mode", "cum", "--counts-from",
                 str(tmp_path / "s.json")])
