"""Round 0b objective pieces (tools/r0b_objective.py; PLAN_ROUND0B_v2 sections 2-3, REVIEW_ROUND0B_v2 NS3/NS4), pure
numpy: the IPO + anchor derivatives against finite differences of the written loss, the cotangent sign convention
(NS3), the shared-token leakage (plan 6.2 #4), the anchor (6.2 #5), every delivery state incl. fail-closed (6.2 #7) and
the known-null calibration on r0-main-2's delivery.json (6.2 #8a). CPU, seconds."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

TREE = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("r0b_objective", TREE / "tools" / "r0b_objective.py")
OB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(OB)
FIX = Path(__file__).resolve().parent / "fixtures" / "r0_main_2_delivery.json"


def written_loss(c_p, c_ns, tau=0.05, lam=1.0):
    """PLAN_ROUND0B_v2 2.2, written independently of the module."""
    k = len(c_ns)
    return sum(((c_p - c) - tau) ** 2 for c in c_ns) / k + lam * max(0.0, -c_p)


@pytest.mark.parametrize("c_p,c_ns", [(0.03, [0.01]), (0.07, [0.02, -0.01]), (-0.04, [0.01, 0.03, -0.02]),
                                      (0.2, [0.25, 0.1, 0.0])])
def test_group_derivatives_match_finite_differences(c_p, c_ns):
    """|c_p| kept away from the eps = 0 anchor kink (REVIEW NS3)."""
    gt = OB.group_terms(c_p, c_ns)
    assert abs(gt["loss"] - written_loss(c_p, c_ns)) < 1e-15
    e = 1e-6
    fd_p = (written_loss(c_p + e, c_ns) - written_loss(c_p - e, c_ns)) / (2 * e)
    assert abs(gt["dL_dc_p"] - fd_p) < 1e-8
    for j in range(len(c_ns)):
        up = list(c_ns); dn = list(c_ns)
        up[j] += e; dn[j] -= e
        fd = (written_loss(c_p, up) - written_loss(c_p, dn)) / (2 * e)
        assert abs(gt["dL_dc_n"][j] - fd) < 1e-8
    assert gt["anchor_on"] == (c_p < 0)


def test_cotangent_sign_convention_pushes_contrast_up():
    """NS3: the trainer's cotangent is d L / d NLL_t and it descends on L. With h < tau, dL/dc_p < 0, so the positive's
    NLL cotangent is POSITIVE (descending lowers its NLL = raises log pi; the same sign as GAW's positives, w m / C > 0)
    and the negative's is NEGATIVE. A global sign flip would invert the experiment."""
    gt = OB.group_terms(0.0, [0.0])
    ref = np.zeros(10, np.float32)
    pos = OB.IPOTokenScale(gt["dL_dc_p"], (2, 8), ref, 0.0)(np.zeros(10, np.float32))
    neg = OB.IPOTokenScale(gt["dL_dc_n"][0], (2, 8), ref, 0.0)(np.zeros(10, np.float32))
    assert gt["dL_dc_p"] < 0 < gt["dL_dc_n"][0]
    assert (pos[2:8] > 0).all() and (neg[2:8] < 0).all()
    assert (pos[:2] == 0).all() and (pos[8:] == 0).all() and (neg[:2] == 0).all() and (neg[8:] == 0).all()
    assert np.isclose(pos[2:8].sum(), -gt["dL_dc_p"] * 1.0)  # sum over C of -(dL/dc)/|C| = -dL/dc


def test_token_scale_records_coupling():
    ref = np.linspace(-2, -1, 12).astype(np.float32)
    nll = np.linspace(1.5, 0.5, 12).astype(np.float32)
    c = OB.code_c(-nll, ref, (3, 9))
    fn = OB.IPOTokenScale(0.1, (3, 9), ref, c)
    fn(nll)
    assert fn.info["coupled"] and fn.info["c_grad"] == c
    fn2 = OB.IPOTokenScale(0.1, (3, 9), ref, c + 1e-12)
    fn2(nll)
    assert not fn2.info["coupled"]


def test_shared_token_leakage_matches_prediction():
    """Plan 6.2 #4 (N1): a uniform shift delta on a block of m tokens shared by the positive's and the negative's code
    spans (unequal lengths) moves L by d L / d delta = (dL/dc_p) m/|C_p| + (dL/dc_n) m/|C_n|, which for k = 1 is
    2 (h - tau) m (1/|C_p| - 1/|C_n|). Measured from the token cotangents (dL/dlogpi_t = -cot_t)."""
    Lp, Ln, m = 10, 24, 6
    c_p, c_n = 0.02, 0.01
    gt = OB.group_terms(c_p, [c_n])
    cp = OB.IPOTokenScale(gt["dL_dc_p"], (0, Lp), np.zeros(Lp), c_p)(np.zeros(Lp, np.float32))
    cn = OB.IPOTokenScale(gt["dL_dc_n"][0], (0, Ln), np.zeros(Ln), c_n)(np.zeros(Ln, np.float32))
    dl_ddelta = -(float(cp[:m].astype(np.float64).sum()) + float(cn[:m].astype(np.float64).sum()))
    pred = 2 * ((c_p - c_n) - 0.05) * m * (1 / Lp - 1 / Ln)
    assert abs(dl_ddelta - pred) < 1e-7
    # identical spans: a shared shift cancels exactly
    cn2 = OB.IPOTokenScale(gt["dL_dc_n"][0], (0, Lp), np.zeros(Lp), c_n)(np.zeros(Lp, np.float32))
    assert abs(float(cp[:m].astype(np.float64).sum()) + float(cn2[:m].astype(np.float64).sum())) < 1e-9


@pytest.mark.parametrize("c_p", [-0.03, -1e-9, 0.0, 1e-9, 0.04])
def test_anchor_fires_iff_negative_code_logratio(c_p):
    """Plan 6.2 #5: the eps = 0 anchor engages iff c_p < 0; its cotangent is +lambda/|C_p| per code token (on NLL),
    zero outside the code span."""
    c_n = c_p - 0.01
    on = OB.group_terms(c_p, [c_n], lam=1.0)
    off = OB.group_terms(c_p, [c_n], lam=0.0)
    assert on["anchor_on"] == (c_p < 0)
    span, n = (3, 11), 16
    a = OB.IPOTokenScale(on["dL_dc_p"], span, np.zeros(n), c_p)(np.zeros(n, np.float32)).astype(np.float64)
    b = OB.IPOTokenScale(off["dL_dc_p"], span, np.zeros(n), c_p)(np.zeros(n, np.float32)).astype(np.float64)
    diff = a - b
    want = 1.0 / (span[1] - span[0]) if c_p < 0 else 0.0
    assert np.allclose(diff[span[0]:span[1]], want, atol=1e-7)
    assert (diff[:span[0]] == 0).all() and (diff[span[1]:] == 0).all()


# ---------------------------------------------------------------------------------------------------------- delivery
def _tr(D, Di, P, N):
    return {"D": D, "D_incorrect": Di, "P": P, "N": N}


def _va(Dv, Pv):
    return {"D_val": Dv, "P_val": Pv}


CASES = {
    "delivered": (_tr(0.03, 0.02, 0.01, -0.02), _va(0.004, 0.0)),
    "undosed": (_tr(0.001, 0.001, 0.002, 0.001), _va(0.001, 0.0)),
    "U-dose": (_tr(0.01, 0.01, 0.006, -0.004), _va(0.002, 0.0)),
    "U-incorrect": (_tr(0.03, 0.005, 0.01, -0.02), _va(0.003, 0.0)),
    "U-displace": (_tr(0.03, 0.02, -0.01, -0.04), _va(0.003, 0.0)),
    "U-displace-val": (_tr(0.03, 0.02, 0.01, -0.02), _va(0.003, -0.03)),
    "U-none": (_tr(0.002, 0.001, 0.02, 0.018), _va(0.0, 0.0)),
    "U-memorise": (_tr(0.03, 0.02, 0.01, -0.02), _va(-0.001, 0.0)),
    "U-memorise-zero": (_tr(0.03, 0.02, 0.01, -0.02), _va(0.0, 0.0)),
    "U-wrongsign": (_tr(-0.02, -0.01, 0.01, 0.03), _va(-0.01, 0.0)),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_delivery_state_branches(name):
    tr, va = CASES[name]
    want = name.replace("-val", "").replace("-zero", "")
    assert OB.delivery_state(tr, va) == want


@pytest.mark.parametrize("hole", ["D", "D_incorrect", "P", "N", "D_val", "P_val"])
@pytest.mark.parametrize("bad", [None, float("nan"), float("inf")])
def test_unmeasurable_is_never_delivered(hole, bad):
    tr, va = CASES["delivered"]
    tr, va = dict(tr), dict(va)
    (tr if hole in tr else va)[hole] = bad
    assert OB.delivery_state(tr, va) == "unmeasurable"
    va2 = {k: v for k, v in CASES["delivered"][1].items() if k != "D_val"}
    assert OB.delivery_state(dict(CASES["delivered"][0]), va2) == "unmeasurable"  # missing D_val


def test_every_state_is_reachable_and_named():
    seen = {OB.delivery_state(*v) for v in CASES.values()}
    assert seen <= set(OB.DELIVERY_STATES)


def _rows_from_delivery(path):
    d = json.loads(path.read_text())
    return [{"task": r["task"], "role": r["role"], "neg_class": r["neg_class"], "c": r["dbar_code"], "code_len": 1,
             "len": 1} for r in d["rows"]]


def test_known_null_calibration_on_r0_main_2():
    """Plan 6.2 #8(a), REVIEW NS4: the written formulas on r0-main-2's judged-weights delivery.json (per-row dbar_code
    = c_r on the code span). Targets recomputed independently (trainer-core, 2026-11-01): D +0.00116408, P +0.01353469,
    N +0.01237061, f+ 177/295 = 0.600000, D_incorrect (reading i, 97 tasks) +0.00225602, D_compile (92) +0.00063030."""
    tr = OB.train_aggregate(_rows_from_delivery(FIX))
    assert tr["groups"] == 134 and tr["pairs"] == 295 and tr["tasks_incorrect"] == 97 and tr["tasks_compile"] == 92
    assert round(tr["D"], 8) == 0.00116408
    assert round(tr["P"], 8) == 0.01353469 and round(tr["N"], 8) == 0.01237061
    assert tr["f_plus"] == 177 / 295
    assert round(tr["D_incorrect"], 8) == 0.00225602 and round(tr["D_compile"], 8) == 0.00063030
    for va in (_va(0.01, 0.0), _va(-0.01, 0.0), {}):  # whatever the held-out side: NOT delivered
        assert OB.delivery_state(tr, va) != "delivered"
    assert OB.delivery_state(tr, _va(0.01, 0.0)) == "U-none"  # |D| < 0.005 while |P|, |N| >= 0.005


def test_val_aggregate_clean_pairs_task_equal():
    rows = [
        {"task": "a", "role": "pos", "c": 0.03, "format_clean": None},
        {"task": "a", "role": "neg", "c": 0.01, "format_clean": True},
        {"task": "a", "role": "neg", "c": 0.05, "format_clean": False},  # dirty: excluded
        {"task": "b", "role": "pos", "c": 0.00, "format_clean": None},
        {"task": "b", "role": "pos", "c": 0.02, "format_clean": None},
        {"task": "b", "role": "neg", "c": 0.04, "format_clean": True},
        {"task": "c", "role": "pos", "c": 0.10, "format_clean": None},
        {"task": "c", "role": "neg", "c": 0.00, "format_clean": False},  # no clean pair: task dropped
    ]
    va = OB.val_aggregate(rows, None, boot=200)
    assert va["tasks"] == 2 and va["pairs"] == 3
    assert math.isclose(va["D_val"], ((0.02) + ((-0.04) + (-0.02)) / 2) / 2)
    assert math.isclose(va["P_val"], (0.03 + 0.01) / 2)
    assert va["f_plus_val"] == 1 / 3
    sub = OB.val_aggregate(rows, {"a"}, boot=200)
    assert sub["tasks"] == 1 and math.isclose(sub["D_val"], 0.02) and sub["ci"] is None


def test_code_c_refuses_out_of_range_span():
    with pytest.raises(ValueError):
        OB.code_c(np.zeros(5), np.zeros(5), (2, 6))
