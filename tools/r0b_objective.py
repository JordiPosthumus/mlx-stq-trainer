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


def norm_spans(span):
    """One span (a, b) or a list of spans [[a, b], ...] (round 1: meta code_spans_nocomment) -> [(a, b), ...]."""
    if span is None or len(span) == 0:
        raise ValueError("no code span")
    if len(span) == 2 and all(isinstance(x, (int, np.integer)) for x in span):
        return [(int(span[0]), int(span[1]))]
    return [(int(x[0]), int(x[1])) for x in span]


def check_spans(spans, n, inside=None):
    """Sorted, non-empty, non-overlapping, within [0, n) (and inside the span `inside` when given); raises."""
    prev = None
    lo, hi = (0, n) if inside is None else (int(inside[0]), int(inside[1]))
    for a, b in spans:
        if not (0 <= lo <= a < b <= hi <= n) or (prev is not None and a < prev):
            raise ValueError(f"spans {spans} not sorted / non-empty / disjoint inside [{lo}, {hi}) of {n}")
        prev = b


def code_c(logp, ref, span):
    """c_r = mean log-ratio over C_r, float64. C_r is the frozen code span [a, b) (offsets into the supervised tokens)
    or, round 1, the union of the comment-free spans (a list of [a, b))."""
    spans = norm_spans(span)
    if len(ref) != len(logp):
        raise ValueError(f"ref length {len(ref)} != {len(logp)} supervised tokens")
    try:
        check_spans(spans, len(logp))
    except ValueError as e:
        raise ValueError(f"code span {span} outside the {len(logp)} supervised tokens: {e}") from None
    if len(spans) == 1:  # the round-0b path, unchanged arithmetic
        a, b = spans[0]
        d = np.asarray(logp, np.float64)[a:b] - np.asarray(ref, np.float64)[a:b]
        return float(d.mean())
    lp, rf = np.asarray(logp, np.float64), np.asarray(ref, np.float64)
    d = np.concatenate([lp[a:b] - rf[a:b] for a, b in spans])
    return float(d.mean())


def group_terms(c_p, c_ns, tau=TAU, lam=ANCHOR_LAMBDA, weights=None):
    """One group's loss and dL/dc for its positive and each negative (unnormalised; the step divides by groups).
    weights=None: omega_j = 1/k (round 0b, unchanged arithmetic). Round 1: weights = omega_j, which must be positive
    and sum to 1 (pair_weight_j / sum pair_weight): L = sum omega_j (h_j - tau)^2 + lambda max(0, -c_p)."""
    k = len(c_ns)
    if k < 1:
        raise ValueError("a group needs at least one negative")
    hs = [c_p - c for c in c_ns]
    if weights is not None:
        w = [float(x) for x in weights]
        if len(w) != k or any(not x > 0 for x in w) or abs(sum(w) - 1.0) > 1e-12:
            raise ValueError(f"pair weights {weights} must be {k} positive values summing to 1")
        ipo = sum(wj * (h - tau) ** 2 for wj, h in zip(w, hs))
        anchor_on = c_p < 0.0
        anchor = lam * max(0.0, -c_p)
        d_p = sum(2.0 * wj * (h - tau) for wj, h in zip(w, hs)) - (lam if anchor_on else 0.0)
        d_ns = [-2.0 * wj * (h - tau) for wj, h in zip(w, hs)]
        return {"loss": ipo + anchor, "ipo": ipo, "anchor": anchor, "anchor_on": anchor_on, "h": hs,
                "dL_dc_p": d_p, "dL_dc_n": d_ns, "weights": w}
    ipo = sum((h - tau) ** 2 for h in hs) / k
    anchor_on = c_p < 0.0
    anchor = lam * max(0.0, -c_p)
    d_p = sum(2.0 * (h - tau) / k for h in hs) - (lam if anchor_on else 0.0)
    d_ns = [-2.0 * (h - tau) / k for h in hs]
    return {"loss": ipo + anchor, "ipo": ipo, "anchor": anchor, "anchor_on": anchor_on, "h": hs,
            "dL_dc_p": d_p, "dL_dc_n": d_ns}


def pair_terms(pairs, anchors, c, tau=TAU):
    """General form of the 0b loss over explicit (winner, loser, weight) pairs and (row, lambda) anchors:
      L = sum w (c_w - c_l - tau)^2 + sum lambda_a max(0, -c_a)
    A normal group is pairs (p, n_j, 1/k) + anchor (p, lambda) (== group_terms). Offline arm C (PLAN_ROUND0B_v3.1 4)
    swaps a group: pairs (n_j, p, 1/k) and a ROLE-following anchor (n_j, lambda/k) on each winner, none on p.
    Returns {loss, ipo, anchor, anchors_on, h: [..], dL_dc: {row key: value}}."""
    d = {}
    ipo = anc = 0.0
    hs, on = [], 0
    for w_key, l_key, wt in pairs:
        h = c[w_key] - c[l_key]
        hs.append(h)
        ipo += wt * (h - tau) ** 2
        d[w_key] = d.get(w_key, 0.0) + 2.0 * wt * (h - tau)
        d[l_key] = d.get(l_key, 0.0) - 2.0 * wt * (h - tau)
    for a_key, lam in anchors:
        if c[a_key] < 0.0:
            on += 1
            anc += lam * (-c[a_key])
            d[a_key] = d.get(a_key, 0.0) - lam
        else:
            d.setdefault(a_key, 0.0)
    return {"loss": ipo + anc, "ipo": ipo, "anchor": anc, "anchors_on": on, "h": hs, "dL_dc": d}


class IPOTokenScale:
    """Token cotangent of the coupled surrogate for one row: cot_t = -(dL/dc_r)/|C_r| on C_r, 0 elsewhere. It also
    recomputes c_r from the grad pass's own NLL (the review's free runtime coupling check): .info['c_grad'] must
    EQUAL the coefficient pass's c_r bitwise, which the driver checks after every row."""

    def __init__(self, dL_dc, span, ref, c_coef):
        self.dL_dc, self.ref, self.c_coef = float(dL_dc), ref, c_coef
        self.spans = norm_spans(span)
        self.span = self.spans[0] if len(self.spans) == 1 else self.spans
        self.info = {}

    def __call__(self, nll):
        n = nll.shape[0]
        c_grad = code_c(-np.asarray(nll, np.float64), self.ref, self.span)
        size = sum(b - a for a, b in self.spans)
        cot = np.zeros(n, np.float32)
        for a, b in self.spans:
            cot[a:b] = np.float32(-self.dL_dc / size)
        self.info = {"c_grad": c_grad, "c_coef": self.c_coef, "coupled": c_grad == self.c_coef, "size": size}
        return cot


# ------------------------------------------------------------------------------------------------------------ delivery
DELIVERY_THRESHOLDS = {"d_min": 0.025, "d_incorrect_min": 0.0125, "p_min": -0.005, "dval_min": 0.0,
                       "pval_min": -0.02, "undosed_max": 0.005, "p_val_max": 0.10, "ub_max": 0.005}


def _mean(v):
    return float(np.mean(v)) if len(v) else float("nan")


def pair_breakdown(groups, key, clean_only=False):
    """Reported only (DATA_ROUND1 v2 4.8): the pair-mean contrast (c_p - c_n) by the NEGATIVE's `key` (pair_kind /
    neg_class), over every (positive, negative) pair of each group; pair-weighted, not task-equal."""
    out = {}
    for rs in groups:
        ps = [r for r in rs if r["role"] == "pos"]
        ns = [r for r in rs if r["role"] == "neg" and (not clean_only or bool(r.get("format_clean")))]
        for p in ps:
            for n in ns:
                k = str(n.get(key))
                d = out.setdefault(k, {"h": [], "tasks": set()})
                d["h"].append(p["c"] - n["c"])
                d["tasks"].add(p["task"])
    return {k: {"D_pairs": _mean(v["h"]), "pairs": len(v["h"]), "tasks": len(v["tasks"]),
                "f_plus": float(np.mean([h > 0 for h in v["h"]]))} for k, v in sorted(out.items())}


def train_aggregate(rows):
    """rows: dicts {task, role, neg_class, c, code_len, len} for the training rows (one group per task, one positive).
    Written formulas (NS4; the targets of test 8a):
      D  = mean_g sum_j (1/k_g)(c_p - c_nj)                         (task-equal)
      D_incorrect / D_compile = mean over tasks having that class of [mean over that class's pairs (c_p - c_n)]
      P  = mean_g c_p ;  N = mean_g mean_j c_nj ;  f+ = unweighted share of all pairs with c_p - c_n > 0
      f+ strata: by code-span length (|C_p| >= |C_n| vs <) and by full supervised length (L_p >= L_n vs <)."""
    groups = {}
    for r in rows:  # round 1 (--fu3): a task may hold 2 groups; per-group terms are averaged within the task
        groups.setdefault((r["task"], r.get("group", r["task"])), []).append(r)
    gD, gP, gN, ginc, gcom = {}, {}, {}, {}, {}
    D, P, N, pairs, inc, com = [], [], [], [], [], []
    strata = {"code_len_p_ge_n": [], "code_len_p_lt_n": [], "len_p_ge_n": [], "len_p_lt_n": []}
    one, multi = {"D": [], "P": [], "N": []}, {"D": [], "P": [], "N": []}
    for (t, _gk), rs in groups.items():
        ps = [r for r in rs if r["role"] == "pos"]
        ns = [r for r in rs if r["role"] == "neg"]
        if len(ps) != 1 or not ns:
            raise ValueError(f"train group {t}: {len(ps)} positives, {len(ns)} negatives")
        p = ps[0]
        hs = [p["c"] - n["c"] for n in ns]
        gD.setdefault(t, []).append(sum(hs) / len(ns))
        gP.setdefault(t, []).append(p["c"])
        gN.setdefault(t, []).append(sum(n["c"] for n in ns) / len(ns))
        pairs += hs
        for n, h in zip(ns, hs):
            strata["code_len_p_ge_n" if p["code_len"] >= n["code_len"] else "code_len_p_lt_n"].append(h > 0)
            strata["len_p_ge_n" if p["len"] >= n["len"] else "len_p_lt_n"].append(h > 0)
        hi = [h for n, h in zip(ns, hs) if n.get("neg_class") == "incorrect"]
        hc = [h for n, h in zip(ns, hs) if n.get("neg_class") == "compile_error"]
        if hi:
            ginc.setdefault(t, []).append(sum(hi) / len(hi))
        if hc:
            gcom.setdefault(t, []).append(sum(hc) / len(hc))
        bucket = one if len(ns) == 1 else multi
        bucket["D"].append(gD[t][-1])
        bucket["P"].append(gP[t][-1])
        bucket["N"].append(gN[t][-1])
    tmean = lambda v: v[0] if len(v) == 1 else sum(v) / len(v)  # noqa: E731  (one group: the value itself)
    D, P, N = [tmean(v) for v in gD.values()], [tmean(v) for v in gP.values()], [tmean(v) for v in gN.values()]
    inc, com = [tmean(v) for v in ginc.values()], [tmean(v) for v in gcom.values()]
    return {"by_pair_kind": pair_breakdown(groups.values(), "pair_kind"),
            "by_neg_class": pair_breakdown(groups.values(), "neg_class"),
            "D": _mean(D), "D_incorrect": _mean(inc), "D_compile": _mean(com), "P": _mean(P), "N": _mean(N),
            "f_plus": float(np.mean([h > 0 for h in pairs])) if pairs else float("nan"),
            "groups": len(D), "pairs": len(pairs), "tasks_incorrect": len(inc), "tasks_compile": len(com),
            "f_plus_strata": {k: {"f_plus": float(np.mean(v)) if v else None, "pairs": len(v)}
                              for k, v in strata.items()},
            "one_neg_groups": {k: _mean(v) for k, v in one.items()} | {"groups": len(one["D"])},
            "multi_neg_groups": {k: _mean(v) for k, v in multi.items()} | {"groups": len(multi["D"])}}


def _betacf(a, b, x):
    """Continued fraction for the regularized incomplete beta (Numerical Recipes 6.4)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return h


def _betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2.0, 0.5, x)
    return 1.0 - tail if t >= 0 else tail


def t_quantile(q, df):
    """Student-t quantile by bisection on t_cdf (no scipy on the training hosts)."""
    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def sign_flip_p(values):
    """Exact one-sided sign-flip permutation p (PLAN_ROUND0B_v3.1 3.2): P(mean of sign-flipped values >= observed mean)
    over all 2^n patterns. Brute force for n <= 20; for larger n (the 40-task offline test) an exact meet-in-the-middle
    count (the two halves' 2^(n/2) sums, sorted, counted with a merge). Ties count as >= (one-sided, conservative)."""
    x = np.asarray(values, np.float64)
    n = len(x)
    if n == 0 or not np.isfinite(x).all():
        return float("nan")
    obs = float(x.sum())
    tol = 1e-12 * max(1.0, float(np.abs(x).sum()))

    def all_sums(v):
        s = np.zeros(1)
        for xi in v:
            s = np.concatenate([s + xi, s - xi])
        return s
    if n <= 20:
        return float(np.mean(all_sums(x) >= obs - tol))
    h = n // 2
    a, b = all_sums(x[:h]), np.sort(all_sums(x[h:]))
    # count pairs with a_i + b_j >= obs - tol  <=>  b_j >= obs - tol - a_i
    cnt = len(b) * len(a) - int(np.searchsorted(b, obs - tol - a, side="left").sum())
    return float(cnt) / float(len(a) * len(b))


def upper_bound(values, q=0.90):
    """One-sided q upper bound: mean + t_{q, n-1} * SE (SE = sd(ddof=1)/sqrt(n))."""
    x = np.asarray(values, np.float64)
    n = len(x)
    if n < 2 or not np.isfinite(x).all():
        return float("nan"), float("nan")
    se = float(x.std(ddof=1) / math.sqrt(n))
    return float(x.mean() + t_quantile(q, n - 1) * se), se


def val_aggregate(rows, tasks=None, *, boot=10000, seed=1031, ci=0.90):
    """rows: dicts {task, role, neg_class, c, format_clean, code_len} for held-out rows. CLEAN pairs only (pos x
    format-clean negative) within `tasks` (the twin-free-12 file) or all tasks. PLAN_ROUND0B_v3.1 3.2, written formulas:
      D_val           = task-equal mean over tasks with >= 1 clean pair of [mean over that task's clean pairs (c_p - c_n)]
      P_val           = task-equal mean (same tasks) of [mean c_p over the task's positives]
      D_val_incorrect = D_val restricted to clean pairs whose negative is 'incorrect' (tasks with >= 1 such pair)
      p_val           = exact one-sided sign-flip p over the task-level D_val values
      UB / SE         = mean + t_{.90, n-1} * SE over the task-level D_val values
      f+_val (unweighted share of clean pairs > 0), D_val within code-length strata, a 90% task bootstrap: reported."""
    by = {}
    for r in rows:
        if tasks is None or r["task"] in tasks:
            by.setdefault(r["task"], []).append(r)
    per_d, per_p, per_inc, pairs = [], [], [], []
    strata = {"code_len_p_ge_n": [], "code_len_p_lt_n": []}
    for t, rs in sorted(by.items()):
        ps = [r for r in rs if r["role"] == "pos"]
        ns = [r for r in rs if r["role"] == "neg" and bool(r.get("format_clean"))]
        hp = [(p, n, p["c"] - n["c"]) for p in ps for n in ns]
        if not hp:
            continue
        per_d.append(sum(h for _, _, h in hp) / len(hp))
        per_p.append(sum(p["c"] for p in ps) / len(ps))
        inc = [h for _, n, h in hp if n.get("neg_class") == "incorrect"]
        if inc:
            per_inc.append(sum(inc) / len(inc))
        pairs += [h for _, _, h in hp]
        for p, n, h in hp:
            if "code_len" in p and "code_len" in n:
                strata["code_len_p_ge_n" if p["code_len"] >= n["code_len"] else "code_len_p_lt_n"].append(h)
    ub, se = upper_bound(per_d)
    out = {"D_val": _mean(per_d), "P_val": _mean(per_p), "D_val_incorrect": _mean(per_inc),
           "tasks": len(per_d), "tasks_incorrect": len(per_inc), "pairs": len(pairs),
           "p_val": sign_flip_p(per_d) if per_d else float("nan"), "UB": ub, "SE": se, "task_D_val": per_d,
           "f_plus_val": float(np.mean([h > 0 for h in pairs])) if pairs else float("nan"),
           "D_val_strata": {k: {"D": _mean(v), "pairs": len(v)} for k, v in strata.items()}, "ci": None,
           "by_pair_kind": pair_breakdown(by.values(), "pair_kind", clean_only=True),
           "by_neg_class": pair_breakdown(by.values(), "neg_class", clean_only=True)}
    if len(per_d) >= 2:
        g = np.random.default_rng(seed)
        arr = np.asarray(per_d, np.float64)
        bs = arr[g.integers(0, len(arr), (boot, len(arr)))].mean(axis=1)
        lo, hi = np.quantile(bs, [(1 - ci) / 2, 1 - (1 - ci) / 2])
        out["ci"] = [float(lo), float(hi)]
    return out


DELIVERY_STATES = ("unmeasurable", "wrong-sign", "undosed", "U-displace", "U-none", "U-dose", "U-incorrect",
                   "U-memorise", "U-heldout-inconclusive", "delivered", "unclassified")


def delivery_state(tr, va, th=None):
    """PLAN_ROUND0B_v3.1 section 3.5: evaluated top-down, the FIRST matching cell wins (exhaustive, exclusive):
       1 unmeasurable            any NaN / inf / missing D, P, N, D_incorrect, D_val, P_val, p_val, UB
       2 wrong-sign              D <= -0.005
       3 undosed                 max(|D|, |P|, |N|) < 0.005 AND P_val >= -0.02
       4 U-displace              P < -0.005 OR P_val < -0.02
       5 U-none                  D < 0.005
       6 U-dose                  0.005 <= D < 0.025
       7 U-incorrect             D >= 0.025 AND D_incorrect < 0.0125
       8 U-memorise              (D, D_inc, P ok) AND D_val <= 0 AND UB < 0.005
       9 U-heldout-inconclusive  (D, D_inc, P ok) AND p_val > 0.10
      10 delivered               D >= 0.025 AND D_inc >= 0.0125 AND P >= -0.005 AND P_val >= -0.02 AND p_val <= 0.10
      11 unclassified            anything else"""
    th = dict(DELIVERY_THRESHOLDS, **(th or {}))
    names = ("D", "D_incorrect", "P", "N")
    vnames = ("D_val", "P_val", "p_val", "UB")
    vals = [tr.get(k) for k in names] + [va.get(k) for k in vnames]
    if any(v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in vals):
        return "unmeasurable"
    D, Di, P, N, Dv, Pv, pv, ub = vals
    u = th["undosed_max"]
    if D <= -u:
        return "wrong-sign"
    if max(abs(D), abs(P), abs(N)) < u and Pv >= th["pval_min"]:
        return "undosed"
    if P < th["p_min"] or Pv < th["pval_min"]:
        return "U-displace"
    if D < u:
        return "U-none"
    if D < th["d_min"]:
        return "U-dose"
    if Di < th["d_incorrect_min"]:
        return "U-incorrect"
    if Dv <= th["dval_min"] and ub < th["ub_max"]:
        return "U-memorise"
    if pv > th["p_val_max"]:
        return "U-heldout-inconclusive"
    if D >= th["d_min"] and Di >= th["d_incorrect_min"] and P >= th["p_min"] and Pv >= th["pval_min"] \
            and pv <= th["p_val_max"]:
        return "delivered"
    return "unclassified"
