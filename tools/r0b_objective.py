"""Round 0b (PLAN_ROUND0B_v2 sections 2-3, REVIEW_ROUND0B_v2 NS3/NS4): pairwise code-span IPO with an eps = 0 code-span
anchor, the coupled-gradient token cotangent, and the code-span delivery aggregator. Pure numpy (no MLX), so every piece
is CPU-testable; tools/r0_train.py wires it into the D19 step.

Notation (one row r, frozen code span C_r = [a, b) in supervised-token offsets, cached scale-0 reference log pi_ref):
  c_r  = (1/|C_r|) sum_{t in C_r} (log pi_theta(t) - log pi_ref(t))                  (float64)
  h_pn = c_p - c_n
  L_g  = sum_j (1/k_g) (h_{p n_j} - tau)^2 + lambda * max(0, -c_p)                 (per group; the step divides by
                                                                                     its number of groups, D19)
  dL/dc_p = sum_j (2/k)(h_j - tau) - lambda * 1[c_p < 0]
  dL/dc_n = -(2/k)(h_pn - tau)
The trainer's token cotangent is d L / d NLL_t (NLL_t = -log pi_t), so for t in C_r: cot_t = -(dL/dc_r) / |C_r|, and 0
outside C_r (NS3: the sign convention; prose / think / json tokens never carry loss)."""
from __future__ import annotations

import math

import numpy as np

TAU = 0.05         # 1 / (2 beta), beta = 10
ANCHOR_LAMBDA = 1.0


def code_c(logp, ref, span):
    """c_r over the frozen code span [a, b) (offsets into the supervised tokens), float64."""
    a, b = int(span[0]), int(span[1])
    if not 0 <= a < b <= len(logp) or len(ref) != len(logp):
        raise ValueError(f"code span {span} outside the {len(logp)} supervised tokens (or ref length {len(ref)})")
    d = np.asarray(logp, np.float64)[a:b] - np.asarray(ref, np.float64)[a:b]
    return float(d.mean())


def group_terms(c_p, c_ns, tau=TAU, lam=ANCHOR_LAMBDA):
    """One group's loss and dL/dc for its positive and each negative (unnormalised; the step divides by groups)."""
    k = len(c_ns)
    if k < 1:
        raise ValueError("a group needs at least one negative")
    hs = [c_p - c for c in c_ns]
    ipo = sum((h - tau) ** 2 for h in hs) / k
    anchor_on = c_p < 0.0
    anchor = lam * max(0.0, -c_p)
    d_p = sum(2.0 * (h - tau) / k for h in hs) - (lam if anchor_on else 0.0)
    d_ns = [-2.0 * (h - tau) / k for h in hs]
    return {"loss": ipo + anchor, "ipo": ipo, "anchor": anchor, "anchor_on": anchor_on, "h": hs,
            "dL_dc_p": d_p, "dL_dc_n": d_ns}


class IPOTokenScale:
    """Token cotangent of the coupled surrogate for one row: cot_t = -(dL/dc_r)/|C_r| on C_r, 0 elsewhere. It also
    recomputes c_r from the grad pass's own NLL (the review's free runtime coupling check): .info['c_grad'] must
    EQUAL the coefficient pass's c_r bitwise, which the driver checks after every row."""

    def __init__(self, dL_dc, span, ref, c_coef):
        self.dL_dc, self.span, self.ref, self.c_coef = float(dL_dc), (int(span[0]), int(span[1])), ref, c_coef
        self.info = {}

    def __call__(self, nll):
        n = nll.shape[0]
        a, b = self.span
        c_grad = code_c(-np.asarray(nll, np.float64), self.ref, self.span)
        cot = np.zeros(n, np.float32)
        cot[a:b] = np.float32(-self.dL_dc / (b - a))
        self.info = {"c_grad": c_grad, "c_coef": self.c_coef, "coupled": c_grad == self.c_coef, "size": b - a}
        return cot


# ------------------------------------------------------------------------------------------------------------ delivery
DELIVERY_THRESHOLDS = {"d_min": 0.025, "d_incorrect_min": 0.0125, "p_min": -0.005, "dval_min": 0.0,
                       "pval_min": -0.02, "undosed_max": 0.005}


def _mean(v):
    return float(np.mean(v)) if len(v) else float("nan")


def train_aggregate(rows):
    """rows: dicts {task, role, neg_class, c, code_len, len} for the training rows (one group per task, one positive).
    Written formulas (NS4; the targets of test 8a):
      D  = mean_g sum_j (1/k_g)(c_p - c_nj)                         (task-equal)
      D_incorrect / D_compile = mean over tasks having that class of [mean over that class's pairs (c_p - c_n)]
      P  = mean_g c_p ;  N = mean_g mean_j c_nj ;  f+ = unweighted share of all pairs with c_p - c_n > 0
      f+ strata: by code-span length (|C_p| >= |C_n| vs <) and by full supervised length (L_p >= L_n vs <)."""
    groups = {}
    for r in rows:
        groups.setdefault(r["task"], []).append(r)
    D, P, N, pairs, inc, com = [], [], [], [], [], []
    strata = {"code_len_p_ge_n": [], "code_len_p_lt_n": [], "len_p_ge_n": [], "len_p_lt_n": []}
    one, multi = {"D": [], "P": [], "N": []}, {"D": [], "P": [], "N": []}
    for t, rs in groups.items():
        ps = [r for r in rs if r["role"] == "pos"]
        ns = [r for r in rs if r["role"] == "neg"]
        if len(ps) != 1 or not ns:
            raise ValueError(f"train group {t}: {len(ps)} positives, {len(ns)} negatives")
        p = ps[0]
        hs = [p["c"] - n["c"] for n in ns]
        D.append(sum(hs) / len(ns))
        P.append(p["c"])
        N.append(sum(n["c"] for n in ns) / len(ns))
        pairs += hs
        for n, h in zip(ns, hs):
            strata["code_len_p_ge_n" if p["code_len"] >= n["code_len"] else "code_len_p_lt_n"].append(h > 0)
            strata["len_p_ge_n" if p["len"] >= n["len"] else "len_p_lt_n"].append(h > 0)
        hi = [h for n, h in zip(ns, hs) if n.get("neg_class") == "incorrect"]
        hc = [h for n, h in zip(ns, hs) if n.get("neg_class") == "compile_error"]
        if hi:
            inc.append(sum(hi) / len(hi))
        if hc:
            com.append(sum(hc) / len(hc))
        bucket = one if len(ns) == 1 else multi
        bucket["D"].append(D[-1])
        bucket["P"].append(P[-1])
        bucket["N"].append(N[-1])
    return {"D": _mean(D), "D_incorrect": _mean(inc), "D_compile": _mean(com), "P": _mean(P), "N": _mean(N),
            "f_plus": float(np.mean([h > 0 for h in pairs])) if pairs else float("nan"),
            "groups": len(D), "pairs": len(pairs), "tasks_incorrect": len(inc), "tasks_compile": len(com),
            "f_plus_strata": {k: {"f_plus": float(np.mean(v)) if v else None, "pairs": len(v)}
                              for k, v in strata.items()},
            "one_neg_groups": {k: _mean(v) for k, v in one.items()} | {"groups": len(one["D"])},
            "multi_neg_groups": {k: _mean(v) for k, v in multi.items()} | {"groups": len(multi["D"])}}


def val_aggregate(rows, tasks=None, *, boot=10000, seed=1031, ci=0.90):
    """rows: dicts {task, role, c, format_clean} for val rows. CLEAN pairs only (pos x format-clean negative), within
    `tasks` (the twin-free-12 file) or all tasks. Written formulas:
      D_val = mean over tasks with >= 1 clean pair of [mean over that task's clean pairs (c_p - c_n)]  (task-equal)
      P_val = mean over those tasks of [mean c_p over the task's positives]
      f+_val = unweighted share of clean pairs with c_p - c_n > 0
      ci = 90% percentile bootstrap over tasks (seeded)."""
    by = {}
    for r in rows:
        if tasks is None or r["task"] in tasks:
            by.setdefault(r["task"], []).append(r)
    per_d, per_p, pairs = [], [], []
    for t, rs in sorted(by.items()):
        ps = [r for r in rs if r["role"] == "pos"]
        ns = [r for r in rs if r["role"] == "neg" and bool(r.get("format_clean"))]
        hs = [p["c"] - n["c"] for p in ps for n in ns]
        if not hs:
            continue
        per_d.append(sum(hs) / len(hs))
        per_p.append(sum(p["c"] for p in ps) / len(ps))
        pairs += hs
    out = {"D_val": _mean(per_d), "P_val": _mean(per_p), "tasks": len(per_d), "pairs": len(pairs),
           "f_plus_val": float(np.mean([h > 0 for h in pairs])) if pairs else float("nan"), "ci": None}
    if len(per_d) >= 2:
        g = np.random.default_rng(seed)
        arr = np.asarray(per_d, np.float64)
        bs = arr[g.integers(0, len(arr), (boot, len(arr)))].mean(axis=1)
        lo, hi = np.quantile(bs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
        out["ci"] = [float(lo), float(hi)]
    return out


DELIVERY_STATES = ("unmeasurable", "undosed", "delivered", "U-memorise", "U-displace", "U-incorrect", "U-dose",
                   "U-wrongsign", "U-none", "unclassified")


def delivery_state(tr, va, th=None):
    """PLAN_ROUND0B_v2 section 3, fail-closed, evaluated in THIS precedence (PLAN v3 / REVIEW F1-F2 may re-order or add
    zones; every state is a separate named branch so an amendment is a one-line change):
      unmeasurable : any NaN / missing quantity (never delivered)
      undosed      : max(|D|, |P|, |N|) < undosed_max
      delivered    : D >= d_min AND D_incorrect >= d_incorrect_min AND P >= p_min AND D_val > dval_min AND P_val >= pval_min
      U-memorise   : D, D_incorrect, P train criteria met but D_val <= dval_min
      U-displace   : D >= d_min and (P < p_min or P_val < pval_min)
      U-incorrect  : D >= d_min, P >= p_min, D_incorrect < d_incorrect_min
      U-dose       : undosed_max <= D < d_min and P >= p_min
      U-wrongsign  : D <= -undosed_max (REVIEW NS1: a wrong-sign contrast is its own cell, never 'none')
      U-none       : |D| < undosed_max while |P| or |N| >= undosed_max
      unclassified : anything else (never delivered)"""
    th = dict(DELIVERY_THRESHOLDS, **(th or {}))
    vals = [tr.get("D"), tr.get("D_incorrect"), tr.get("P"), tr.get("N"), va.get("D_val"), va.get("P_val")]
    if any(v is None or not isinstance(v, (int, float)) or not math.isfinite(v) for v in vals):
        return "unmeasurable"
    D, Di, P, N, Dv, Pv = vals
    u = th["undosed_max"]
    if max(abs(D), abs(P), abs(N)) < u:
        return "undosed"
    train_ok = D >= th["d_min"] and Di >= th["d_incorrect_min"] and P >= th["p_min"]
    if train_ok and Dv > th["dval_min"] and Pv >= th["pval_min"]:
        return "delivered"
    if train_ok and Dv <= th["dval_min"] and Pv >= th["pval_min"]:
        return "U-memorise"
    if D >= th["d_min"] and (P < th["p_min"] or Pv < th["pval_min"]):
        return "U-displace"
    if D >= th["d_min"] and P >= th["p_min"] and Di < th["d_incorrect_min"]:
        return "U-incorrect"
    if u <= D < th["d_min"] and P >= th["p_min"]:
        return "U-dose"
    if D <= -u:
        return "U-wrongsign"
    if abs(D) < u and (abs(P) >= u or abs(N) >= u):
        return "U-none"
    return "unclassified"
