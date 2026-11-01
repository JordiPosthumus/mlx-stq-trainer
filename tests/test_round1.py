"""Round-1 trainer contract (DATA_ROUND1 v2 4.4-4.6, REVIEW_DATA_ROUND1 B1 / S11): comment-free code spans as C_r,
pair weights omega_j = pw_j / sum pw, per-task group weights 1/n_groups_task, and the fail-closed load checks.
CPU, the linear fake model of test_r0_gaw (no GPU)."""
import json
import math

import numpy as np
import pytest

import test_r0_gaw as G
import test_r0b_driver as D
from exl3_mlx import stqtrain as T

R0 = G.R0
OB = D.OB


# ------------------------------------------------------------------------------------------------ c_r over spans
def test_code_c_over_comment_free_spans_matches_numpy_reference():
    g = np.random.default_rng(0)
    lp, ref = g.normal(-1, 0.5, 40), g.normal(-1, 0.5, 40)
    code_span = (5, 30)
    # a fixture with comments: tokens 9..12 are a // comment, 20..23 a /* */ block -> removed
    nocomment = [(5, 9), (13, 20), (24, 30)]
    keep = np.r_[5:9, 13:20, 24:30]
    want = float(np.mean(lp[keep].astype(np.float64) - ref[keep].astype(np.float64)))
    got = OB.code_c(lp, ref, nocomment)
    assert abs(got - want) < 1e-15
    assert abs(OB.code_c(lp, ref, code_span) - got) > 1e-6  # planted: the full span is a different C_r
    assert OB.code_c(lp, ref, code_span) == OB.code_c(lp, ref, [code_span])  # one span == the round-0b path
    for bad in ([(5, 9), (8, 12)], [(13, 20), (5, 9)], [(5, 5)], [(30, 41)]):
        with pytest.raises(ValueError):
            OB.code_c(lp, ref, bad)


def test_token_scale_puts_cotangent_on_spans_only_and_couples():
    g = np.random.default_rng(1)
    nll = g.random(30).astype(np.float32)
    ref = -nll.astype(np.float64) + g.normal(0, 0.1, 30)
    spans = [(2, 6), (10, 13)]
    c = OB.code_c(-nll.astype(np.float64), ref, spans)
    fn = OB.IPOTokenScale(0.7, spans, ref, c)
    cot = fn(nll)
    mask = np.zeros(30, bool)
    mask[2:6] = mask[10:13] = True
    assert np.all(cot[~mask] == 0) and np.allclose(cot[mask], -0.7 / 7)
    assert fn.info["coupled"] and fn.info["size"] == 7


def test_group_terms_weights_match_pair_terms_and_default_is_1_over_k():
    c = {"p": 0.03, "n1": -0.02, "n2": 0.01, "n3": -0.04}
    pw = [1.0, 0.5, 1.0]
    w = [x / sum(pw) for x in pw]
    gt = OB.group_terms(c["p"], [c["n1"], c["n2"], c["n3"]], weights=w)
    pt = OB.pair_terms([("p", n, wj) for n, wj in zip(("n1", "n2", "n3"), w)], [("p", 1.0)], c)
    assert abs(gt["loss"] - pt["loss"]) < 1e-15 and abs(gt["dL_dc_p"] - pt["dL_dc"]["p"]) < 1e-15
    assert all(abs(a - pt["dL_dc"][n]) < 1e-15 for a, n in zip(gt["dL_dc_n"], ("n1", "n2", "n3")))
    eq = OB.group_terms(c["p"], [c["n1"], c["n2"], c["n3"]], weights=[1 / 3] * 3)
    base = OB.group_terms(c["p"], [c["n1"], c["n2"], c["n3"]])
    assert abs(eq["loss"] - base["loss"]) < 1e-15
    for bad in ([0.5, 0.5], [1.0, 0.0, 0.0], [0.5, 0.5, 0.5]):
        with pytest.raises(ValueError):
            OB.group_terms(c["p"], [c["n1"], c["n2"], c["n3"]], weights=bad)


# ------------------------------------------------------------------------------------------------ driver, coupled path
class _A1(D._A):
    round1 = True
    offline_armc = None


def _round1_groups(tmp):
    groups = D._fixture_rows(tmp)
    for gi, g in enumerate(groups):
        task = "T0" if gi < 2 else f"T{gi}"
        for j, r in enumerate(g):
            a, b = r["code_span"]
            r["task"] = task
            r["n_groups_task"] = 2 if gi < 2 else 1
            r["code_spans_nocomment"] = [(a, a + 1), (a + 2, b)] if b - a >= 3 else [(a, b)]
            if j:
                r["pair_weight"] = 0.5 if j % 2 == 0 else 1.0
    return groups


def _round1_loss(fm, groups, lora, scale, ref, lam=1.0):
    tot = 0.0
    for g in groups:
        cs = [OB.code_c(fm.logprob(r, lora, scale), ref[R0.row_id(r)], r["code_spans_nocomment"]) for r in g]
        pw = [r["pair_weight"] for r in g[1:]]
        w = [x / sum(pw) for x in pw]
        gl = sum(wj * ((cs[0] - c) - 0.05) ** 2 for wj, c in zip(w, cs[1:])) + lam * max(0.0, -cs[0])
        tot += gl / g[0]["n_groups_task"]
    return tot


def test_round1_fd_through_the_coupled_path(tmp_path, monkeypatch):
    groups = _round1_groups(tmp_path)
    assert any(len(r["code_spans_nocomment"]) > 1 for g in groups for r in g)
    info = R0.round1_contract(groups, [], _A1())
    assert info["multi_group_tasks"] == 1
    fm = G.FakeModel("x")
    lora = T.tensors_to_lora(T.load_tensors(D._nonzero_init(tmp_path)), G.LAYERS, G.SITES)
    ref = {R0.row_id(r): fm.logprob(r, lora, 0.0) for g in groups for r in g}
    acc, _, info, stop = R0.ipo_step_grads(fm, groups, lora, 2.0, ref, _A1(), {})
    assert stop is None and info["coupled"] == sum(len(g) for g in groups)
    monkeypatch.setattr(D, "_total_loss", _round1_loss)  # _fd_check differentiates the round-1 written loss
    assert D._fd_check(groups, fm, lora, ref, acc) <= 1e-3
    assert R0.step_divisor(groups, _A1()) == 2.0  # T0's two groups count 0.5 each + T2
    assert R0.step_divisor(groups, D._A()) == 3  # round 0b: the group count


@pytest.mark.parametrize("defect", ["full_span", "unweighted", "no_task_weight"])
def test_round1_planted_defects_go_red(tmp_path, monkeypatch, defect):
    groups = _round1_groups(tmp_path)
    R0.round1_contract(groups, [], _A1())
    fm = G.FakeModel("x")
    lora = T.tensors_to_lora(T.load_tensors(D._nonzero_init(tmp_path)), G.LAYERS, G.SITES)
    ref = {R0.row_id(r): fm.logprob(r, lora, 0.0) for g in groups for r in g}
    if defect == "full_span":
        for g in groups:
            for r in g:
                r["c_spans"] = r["code_span"]
    elif defect == "unweighted":
        for g in groups:
            for r in g[1:]:
                r["pair_weight"] = 1.0
    else:
        monkeypatch.setattr(R0, "group_weight", lambda g, a: 1.0)
    acc, _, _, stop = R0.ipo_step_grads(fm, groups, lora, 2.0, ref, _A1(), {})
    assert stop is None
    if defect == "unweighted":  # the driver now trains 1/k; the written loss keeps the real weights
        for g in groups:
            for j, r in enumerate(g[1:], 1):
                r["pair_weight"] = 0.5 if j % 2 == 0 else 1.0
    monkeypatch.setattr(D, "_total_loss", _round1_loss)
    assert D._fd_check(groups, fm, lora, ref, acc) > 1e-2, f"planted defect {defect} was not caught"


# ------------------------------------------------------------------------------------------------ fail-closed contract
@pytest.mark.parametrize("mut", ["no_spans", "no_pw", "zero_pw", "ngt_wrong", "ngt_bool", "armc"])
def test_round1_contract_fails_closed(tmp_path, mut):
    groups = _round1_groups(tmp_path)
    a = _A1()
    if mut == "no_spans":
        groups[1][0]["code_spans_nocomment"] = None
    elif mut == "no_pw":
        groups[0][1]["pair_weight"] = None
    elif mut == "zero_pw":
        groups[2][1]["pair_weight"] = 0.0
    elif mut == "ngt_wrong":
        for r in groups[2]:
            r["n_groups_task"] = 2
    elif mut == "ngt_bool":
        for r in groups[2]:
            r["n_groups_task"] = True
    else:
        class _B(_A1):
            offline_armc = "x"
        a = _B()
    with pytest.raises(SystemExit):
        R0.round1_contract(groups, [], a)


def test_loader_refuses_spans_outside_code_span(tmp_path):
    rows = [{"input_ids": list(range(1, 41)), "loss_start": 10}, {"input_ids": list(range(2, 42)), "loss_start": 10}]
    meta = [{"role": "pos", "weight": 0.0, "group": 0, "task": "t", "tokens": 30, "code_span": [5, 20],
             "code_spans_nocomment": [[5, 9], [12, 22]]},
            {"role": "neg", "weight": 0.0, "group": 0, "task": "t", "tokens": 30, "code_span": [5, 20],
             "code_spans_nocomment": [[5, 20]]}]
    p = tmp_path / "x.rows.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (tmp_path / "x.rows.jsonl.meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="code_spans_nocomment"):
        R0.load_groups(p, {}, 4096, val=True)
    meta[0]["code_spans_nocomment"] = [[5, 9], [12, 20]]
    (tmp_path / "x.rows.jsonl.meta.json").write_text(json.dumps(meta))
    class _Any(dict):
        def get(self, k, d=None):
            return "e"
    g = R0.load_groups(p, _Any(), 4096, val=True)
    assert g[0][0]["code_spans_nocomment"] == [(5, 9), (12, 20)] and g[0][0]["c_spans"] == (5, 20)


# ------------------------------------------------------------------------------------------------ delivery reporting
def _r(task, group, role, c, kind=None, cls=None, clean=True):
    return {"task": task, "group": group, "role": role, "c": c, "pair_kind": kind, "neg_class": cls,
            "format_clean": clean, "code_len": 10, "len": 20}


def test_train_aggregate_two_groups_per_task_are_task_equal():
    rows = [_r("A", 0, "pos", 0.2), _r("A", 0, "neg", 0.0, "di06:H:L2", "incorrect"),
            _r("A", 1, "pos", 0.1), _r("A", 1, "neg", 0.05, "sushi:O:h0", "compile_error"),
            _r("B", 2, "pos", 0.0), _r("B", 2, "neg", 0.3, "sushi:O:h0", "incorrect")]
    tr = OB.train_aggregate(rows)
    assert abs(tr["D"] - (((0.2 + 0.05) / 2) + (-0.3)) / 2) < 1e-15  # task A = mean of its 2 groups
    assert tr["groups"] == 2 and tr["pairs"] == 3
    bk = tr["by_pair_kind"]
    assert bk["sushi:O:h0"]["pairs"] == 2 and abs(bk["sushi:O:h0"]["D_pairs"] - (0.05 - 0.3) / 2) < 1e-15
    assert tr["by_neg_class"]["incorrect"]["tasks"] == 2
    one = OB.train_aggregate([_r("A", 0, "pos", 0.2), _r("A", 0, "neg", 0.0)])
    assert one["D"] == 0.2  # one group per task: the round-0b value exactly


def test_val_breakdown_counts_clean_pairs_only():
    rows = [_r("A", "A", "pos", 0.1), _r("A", "A", "neg", 0.0, "di06t:T:think", "incorrect"),
            _r("A", "A", "neg", -0.2, "di06t:T:think", "incorrect", clean=False)]
    va = OB.val_aggregate(rows, None, boot=10)
    assert va["by_pair_kind"]["di06t:T:think"]["pairs"] == 1
