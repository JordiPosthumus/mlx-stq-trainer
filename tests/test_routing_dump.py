"""tools/routing_dump.py report half (CPU, instant): coverage counts, position mapping, accumulation, bit groups,
split-half, generic overlap, the --report-only CLI."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

TREE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("routing_dump", TREE / "tools" / "routing_dump.py")
RD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RD)


def test_n_cover_exact():
    c = np.zeros(384)
    c[[5, 9, 200, 300]] = [50, 30, 15, 5]  # cum 0.50, 0.80, 0.95, 1.00
    assert [RD.n_cover(c, q) for q in (0.5, 0.8, 0.9, 0.95, 0.99)] == [1, 2, 3, 3, 4]
    assert RD.n_cover(np.zeros(8), 0.5) == 0
    u = np.ones(384)
    assert RD.n_cover(u, 0.5) == 192 and RD.n_cover(u, 0.99) == 381  # ceil(0.99*384)=381 (380.16)


def test_top_n_ties_by_id_and_bit_group():
    c = np.array([3, 5, 5, 1, 5])
    assert RD.top_n(c, 2) == [1, 2]
    sizes = [26, 29, 52, 277]
    assert RD.bit_group(sizes, 0) == (0, 0) and RD.bit_group(sizes, 25) == (0, 25)
    assert RD.bit_group(sizes, 26) == (1, 0) and RD.bit_group(sizes, 383) == (3, 276)
    with pytest.raises(IndexError):
        RD.bit_group(sizes, 384)


def test_spans_follow_the_logit_position():
    # input_ids length 11 -> S = 10 positions; loss_start 6: supervised offsets 0..4 decided at positions 5..9
    r = {"loss_start": 6, "code_span": (1, 3), "input_ids": list(range(11))}
    (clo, chi), (alo, ahi) = RD.spans_of(r, 10)
    assert (clo, chi) == (6, 8) and (alo, ahi) == (5, 10)


def test_accumulate_counts_and_weights():
    acc = {"code": np.zeros(8), "code_w": np.zeros(8)}
    idx = np.array([[0, 1], [1, 2], [7, 7]], np.int16)
    w = np.array([[0.5, 0.5], [0.25, 0.75], [1.0, 2.0]], np.float32)
    RD.accumulate(acc, "code", idx, w, 0, 2, 8)
    assert acc["code"].tolist() == [1, 2, 1, 0, 0, 0, 0, 0]
    assert np.allclose(acc["code_w"], [0.5, 0.75, 0.75, 0, 0, 0, 0, 0])
    RD.accumulate(acc, "code", idx, w, 2, 2, 8)  # empty range adds nothing
    assert acc["code"].sum() == 4


def test_split_half_identical_tasks_is_one():
    base = np.arange(64, dtype=float)
    tc = {f"t{i}": base.copy() for i in range(10)}
    sh = RD.split_half(tc, 8)
    assert sh["mean"] == 1.0 and sh["min"] == 1.0
    assert RD.split_half({"a": base}, 8) is None


def _gm(n=384, seed=0):
    g = np.random.default_rng(seed)
    code = g.pareto(1.0, n) * 10
    return {"code": code.tolist(), "answer": (code + g.random(n) * 5).tolist(),
            "val_code": (code * g.uniform(0.8, 1.2, n)).tolist()}


def test_report_only_cli(tmp_path):
    gm = {"36": _gm(seed=1), "37": _gm(seed=2)}
    tc = {L: {f"t{i}": (np.asarray(gm[L]["code"]) * (1 + 0.01 * i)).tolist() for i in range(6)} for L in gm}
    gi = {L: {"sizes": [26, 29, 52, 277], "bpw": [2.5, 2.0, 1.625, 1.5]} for L in gm}
    usage = {"version": 1, "tokens": 10, "top_k": 6, "layers": [list(range(384, 0, -1))] * 40}
    (tmp_path / "gate_mass.json").write_text(json.dumps(gm))
    (tmp_path / "task_code.json").write_text(json.dumps(tc))
    (tmp_path / "group_info.json").write_text(json.dumps(gi))
    (tmp_path / "u.json").write_text(json.dumps(usage))
    RD.main(["--out", str(tmp_path), "--report-only", "--usage", str(tmp_path / "u.json"), "--top-n", "22"])
    rep = json.loads((tmp_path / "report.json").read_text())
    r = rep["layers"]["36"]
    code = np.asarray(gm["36"]["code"])
    sel = RD.top_n(code, 22)
    assert r["selected"]["experts"] == sel
    assert abs(r["selected"]["train_code_covered"] - code[sel].sum() / code.sum()) < 1e-12
    assert sum(r["selected"]["group_mix"]) == 22
    assert r["selected"]["bit_group"][str(sel[0])]["g"] == RD.bit_group([26, 29, 52, 277], sel[0])[0]
    assert r["split_half_jaccard"]["mean"] == 1.0  # every task proportional -> same top set
    # generic usage descending by id: rank of expert e is e + 1
    assert r["generic"]["selected_generic_rank"] == sorted(e + 1 for e in sel)
    assert r["generic"]["selected_in_generic_bottom_half"] == sum(e >= 192 for e in sel)
    assert r["code"]["n50"] == RD.n_cover(code, 0.5) and r["code"]["ever"] == int((code > 0).sum())
    assert "| 36 | code |" in (tmp_path / "report.md").read_text()


def test_pick_cpu_rows_distinct_tasks_pos_neg():
    def g(task, i0, roles):
        return [{"task": task, "role": ro, "i": i0 + j} for j, ro in enumerate(roles)]
    tg = [g("a", 0, ["pos", "neg", "neg"]), g("a", 3, ["pos", "neg"]), g("b", 5, ["pos", "neg"]),
          g("c", 7, ["neg", "pos"])]
    vg = [g("x", 0, ["pos", "pos", "neg"]), g("y", 3, ["neg"])]
    p = RD.pick_cpu_rows(tg, vg, n_train=5, n_val=5)
    assert [k for k, _, _ in p] == ["t0000", "t0001", "t0005", "t0006", "t0008", "t0007", "v0000", "v0002"]


def test_merge_routes_matches_direct_accumulation(tmp_path):
    rng = np.random.default_rng(3)
    rmap, direct = {}, {"code": np.zeros(384), "val_code": np.zeros(384)}
    for key, split in (("t0001", "t"), ("v0002", "v")):
        S = 30
        ix = rng.integers(0, 384, (S, 6)).astype(np.int16)
        w = rng.random((S, 6)).astype(np.float32)
        np.savez(tmp_path / f"routes_{key}.npz", L0_idx=ix, L0_w=w, L5_idx=ix, L5_w=w)
        rmap[key] = {"split": split, "task": "a", "role": "pos", "loss_start": 10, "code_span": [3, 12], "S": S}
        direct["code" if split == "t" else "val_code"] += np.bincount(ix[12:21].ravel(), minlength=384)
    gm, tc, tcw = RD.merge_routes(tmp_path, rmap, [0, 5], 384)
    assert np.isclose(sum(tcw["0"]["a"]), sum(np.load(tmp_path / "routes_t0001.npz")["L0_w"][12:21].ravel()))
    assert np.array_equal(gm["0"]["code"], direct["code"]) and np.array_equal(gm["5"]["val_code"], direct["val_code"])
    assert np.array_equal(tc["0"]["a"], direct["code"])
