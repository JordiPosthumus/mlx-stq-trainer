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


def test_exclude_groups_builds_mass_from_kept_tasks_only(tmp_path):
    rng = np.random.default_rng(5)
    tasks = [f"task{i}" for i in range(6)]
    tc = {L: {t: rng.random(64).tolist() for t in tasks} for L in ("36", "37")}
    (tmp_path / "tc.json").write_text(json.dumps(tc))
    (tmp_path / "gm.json").write_text(json.dumps({L: {"code": [0.0] * 64, "all": [1.0] * 64} for L in tc}))
    (tmp_path / "held.txt").write_text("# comment\n3\ttask1\tk=2\n9\ttask4\tk=1\n")
    SE.main([str(tmp_path / "gm.json"), str(tmp_path / "sel.json"), "--mode", "topn", "--n", "5", "--task-code",
             str(tmp_path / "tc.json"), "--exclude-groups", str(tmp_path / "held.txt"), "--report", str(tmp_path / "r.json")])
    sel = json.loads((tmp_path / "sel.json").read_text())
    for L in tc:
        want = np.sum([np.asarray(tc[L][t]) for t in tasks if t not in ("task1", "task4")], axis=0)
        assert sel[L] == sorted(np.argsort(-want, kind="stable")[:5].tolist())
    rep = json.loads((tmp_path / "r.json").read_text())
    assert rep["group_filter"]["tasks_used"] == 4 and rep["group_filter"]["mode"] == "exclude_groups"
    SE.main([str(tmp_path / "gm.json"), str(tmp_path / "keep.json"), "--mode", "topn", "--n", "5", "--task-code",
             str(tmp_path / "tc.json"), "--groups", str(tmp_path / "held.txt")])
    keep = json.loads((tmp_path / "keep.json").read_text())
    want = np.asarray(tc["36"]["task1"]) + np.asarray(tc["36"]["task4"])
    assert keep["36"] == sorted(np.argsort(-want, kind="stable")[:5].tolist())


def test_group_filter_refuses_unknown_task_and_missing_task_code(tmp_path):
    (tmp_path / "tc.json").write_text(json.dumps({"36": {"a": [1.0] * 8}}))
    (tmp_path / "gm.json").write_text(json.dumps({"36": {"code": [1.0] * 8}}))
    (tmp_path / "g.txt").write_text("1\tnot_a_task\n")
    with pytest.raises(SystemExit):
        SE.main([str(tmp_path / "gm.json"), str(tmp_path / "o.json"), "--mode", "topn", "--n", "2", "--task-code",
                 str(tmp_path / "tc.json"), "--exclude-groups", str(tmp_path / "g.txt")])
    with pytest.raises(SystemExit):
        SE.main([str(tmp_path / "gm.json"), str(tmp_path / "o.json"), "--mode", "topn", "--exclude-groups",
                 str(tmp_path / "g.txt")])
