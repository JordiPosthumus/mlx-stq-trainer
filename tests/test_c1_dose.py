"""PLAN_C1_DOSE GP1 / GC1 (CPU): --capacity fills objective / epochs / rpp and refuses conflicts; lr is the only
override and only to the logged calibrated value (any lr in calibrate mode); R_cal selection refuses held-out / val
rows and falls back to the steps 1-2 rows; M = mean |c_r| equals a hand computation and the coefficient pass's c_r
bitwise on the same state; stability stats."""
import argparse
import json

import numpy as np
import pytest

import test_capacity_preset as CP
import test_r0b_driver as D

R0, OB = D.R0, D.OB


def test_capacity_fills_objective_epochs_rpp_from_none(tmp_path, monkeypatch):
    a, shas, _ = CP._ns(tmp_path)
    assert a.objective is None and a.max_epochs is None and a.rows_per_pass is None
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    R0.capacity_preset(a)
    assert (a.objective, a.max_epochs, a.rows_per_pass, a.lr) == ("ipo_code", 2, 2, 1e-4)


@pytest.mark.parametrize("k,v", [("objective", "gaw"), ("max_epochs", 1), ("rows_per_pass", 1), ("lr", 2e-4)])
def test_capacity_refuses_conflicting_explicit_values(tmp_path, monkeypatch, k, v):
    a, shas, _ = CP._ns(tmp_path, **{k: v})
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    with pytest.raises(SystemExit):
        R0.capacity_preset(a)


def test_lr_override_only_to_the_logged_calibrated_value(tmp_path, monkeypatch):
    a, shas, _ = CP._ns(tmp_path, lr=4e-4)
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    monkeypatch.setattr(R0, "CAPACITY_LR_CAL", 4e-4)
    R0.capacity_preset(a)
    assert a.lr == 4e-4
    b, _, _ = CP._ns(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path, lr=8e-4)
    with pytest.raises(SystemExit, match="calibrated lr"):
        R0.capacity_preset(b)


def test_calibrate_mode_accepts_a_grid_lr(tmp_path, monkeypatch):
    a, shas, _ = CP._ns(tmp_path, lr=1.6e-3, calibrate_dose="rcal.jsonl")
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    R0.capacity_preset(a)
    assert a.lr == 1.6e-3


def _rows(tag, n, group0=0):
    return [[{"i": f"{tag}{g}{j}", "input_ids": [1000 * (ord(tag[0])) + 10 * g + j] * 5, "loss_start": 2,
              "role": "pos" if j == 0 else "neg", "group": group0 + g, "task": f"{tag}t{g}", "code_span": (0, 2)}
             for j in range(2)] for g in range(n)]


def test_rcal_refuses_heldout_and_val_rows():
    tr, ho, va = _rows("t", 6), _rows("h", 3), _rows("v", 2)
    given = [r for g in tr for r in g][:8] + [ho[0][0], va[1][1]]
    q, rec = R0.rcal_rows(given, tr, ho, va, 4)
    ids = {R0.row_id(r) for r in q}
    assert R0.row_id(ho[0][0]) not in ids and R0.row_id(va[1][1]) not in ids and len(q) == 8
    assert set(rec["refused_heldout_or_val"]) == {R0.row_id(ho[0][0]), R0.row_id(va[1][1])}


def test_rcal_qualifying_rows_and_fallback():
    tr, ho, va = _rows("t", 6), _rows("h", 3), _rows("v", 2)
    given = [r for g in tr for r in g][:9]
    q, rec = R0.rcal_rows(given, tr, ho, va, 4)
    assert len(q) == 9 and rec["source"].startswith("given")
    outsider = {"i": "x", "input_ids": [7, 7, 7, 7], "loss_start": 1, "role": "pos", "code_span": (0, 1)}
    q, rec = R0.rcal_rows([outsider] + given[:3], tr, ho, va, 4)
    assert [r["i"] for r in q] == [r["i"] for g in tr[:8] for r in g][:8] and rec["source"].startswith("fallback")


def test_dose_m_matches_hand_and_the_coefficient_pass_bitwise(tmp_path):
    groups, fm, lora, ref = D._setup_fd(tmp_path)
    rows = [r for g in groups for r in g]
    m, cs = R0.dose_m(fm, rows, lora, 2.0, ref)
    hand = []
    for r in rows:
        lp = np.asarray(fm.logprob(r, lora, 2.0), np.float64)
        a_, b_ = r["code_span"]
        hand.append(float(np.mean(lp[a_:b_] - np.asarray(ref[R0.row_id(r)], np.float64)[a_:b_])))
    assert cs == hand and m == float(np.mean(np.abs(hand)))
    _, _, info, stop = R0.ipo_step_grads(fm, groups, lora, 2.0, ref, D._A(), {})
    assert stop is None and [info["c"][R0.row_id(r)] for r in rows] == cs  # same state -> bitwise


def test_stab_stats():
    old = {"blocks.36.ffn.experts.4.w1.lora_b": np.zeros((2, 3), np.float32),
           "blocks.36.ffn.experts.5.w1.lora_b": np.zeros((2, 3), np.float32),
           "blocks.36.attn.linears.wq_a.lora_b": np.zeros((2, 2), np.float32),
           "blocks.36.ffn.experts.4.w1.lora_a": np.zeros((3, 2), np.float32)}
    new = {k: v.copy() for k, v in old.items()}
    new["blocks.36.ffn.experts.4.w1.lora_b"][0, 0] = 3.0
    new["blocks.36.ffn.experts.5.w1.lora_b"][1, 1] = -4.0
    new["blocks.36.attn.linears.wq_a.lora_b"][0, 1] = 1.0
    st = R0.stab_stats(old, new)
    assert st["dB_fro_by_site"] == {"w1": 5.0, "wq_a": 1.0} and st["b_maxabs_max"] == 4.0
    assert st["b_fro"]["blocks.36.ffn.experts.5.w1.lora_b"] == 4.0 and st["b_numel"]["blocks.36.attn.linears.wq_a.lora_b"] == 4


def test_train_only_calibration_accepts_a_grid_lr(tmp_path, monkeypatch):
    a, shas, _ = CP._ns(tmp_path, lr=4.5e-4, calibrate_train_only="armA")
    monkeypatch.setattr(R0, "CAPACITY_SHA", shas)
    R0.capacity_preset(a)
    assert a.lr == 4.5e-4
