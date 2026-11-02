"""PLAN_C1 v2 section 4-5 (G10): the c1 screen verdict, fail-closed. Each criterion is TRUE / FALSE / None (None =
an input it needs is missing or non-finite); the decision table is first-match-wins in the B1 order:
  #1  4' (health, A' and C')        FALSE or None -> fix, re-run; no reading
  #2  3' (update path)              FALSE or None -> investigate; no reading
  #3  WS  TRUE -> implementation suspect           (None -> UNDECIDABLE)
  #4  UD  TRUE -> dose-limited                     (None -> UNDECIDABLE)
  #5  V4b' TRUE -> held-out test non-discriminating; STOP (None -> UNDECIDABLE)
  #6  2'  TRUE -> screen-positive held-out contrast (None -> UNDECIDABLE)
  #7/#8/#9  2' FALSE and 1' FALSE / TRUE / INCONCLUSIVE   (1' None -> UNDECIDABLE)
1' pairs A' with A over the 28 trained groups (m_g(A') - m_g(A), exact one-sided sign-flip via r0b_objective.sign_flip_p:
brute force <= 20, meet-in-the-middle above; exact, no Monte-Carlo). Report-only: dose ratios (row-mean |c_r| on code,
A'/A train and held-out; P(A')/P(A); C'/C own-label D), D(A') vs D(B), the paired 40-task held-out A' - A sign-flip.
  python tools/c1_offline_verdict.py --a1 A'_DIR --c1 C'_DIR --a A_DIR --c C_DIR --suite SUITE_IPO_DIR
         --armc SWAP.txt --data round0.rows.jsonl [--b B_DIR] > verdict.json"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parent
sys.path.insert(0, str(TREE.parent / "src"))
sys.path.insert(0, str(TREE))
import r0b_objective as OB  # noqa: E402

WS_D = -0.005
UD_MAX = 0.005
UD_C_OWN = 0.5 * 0.023118  # = 0.011559
P_MAX = 0.10
UPD_X = 2.0
BSTEP = (0.5, 1.5)


def fin(*xs):
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in xs)


def read_log(d):
    p = Path(d) / "log.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else None


def upd12(log):
    if not log:
        return float("nan")
    v = [e["update_over_lr"]["median"] for e in log if e.get("event") == "step" and e.get("step") in (1, 2)
         and e.get("update_over_lr")]
    return sum(v) / len(v) if len(v) == 2 else float("nan")


def bstep1(log):
    for e in log or []:
        if e.get("event") == "step" and e.get("step") == 1:
            b = e.get("b_step_mean_over_lr") or {}
            return b.get("median")
    return None


def task_m(train_rows):
    """Per-task m_g = mean_j (c_p - c_nj) under TRUE labels (the 1' pairing vector)."""
    by = {}
    for r in train_rows:
        by.setdefault(r["task"], []).append(r)
    out = {}
    for t, rs in sorted(by.items()):
        p = [r for r in rs if r["role"] == "pos"]
        ns = [r for r in rs if r["role"] == "neg"]
        if len(p) != 1 or not ns:
            raise ValueError(f"task {t}: {len(p)} positives / {len(ns)} negatives")
        out[t] = sum(p[0]["c"] - n["c"] for n in ns) / len(ns)
    return out


def health(run):
    """run: {offline, log, infra_stop} -> TRUE / FALSE / None."""
    if run is None or run.get("offline") is None or run.get("log") is None:
        return None
    if run.get("infra_stop"):
        return False
    done = [e for e in run["log"] if e.get("event") == "done"]
    if not done or done[-1].get("stop") is not None:
        return False
    evals = [e for e in run["log"] if e.get("event") == "eval"]
    if evals and evals[-1].get("guard_tripped"):
        return False
    steps = [e for e in run["log"] if e.get("event") == "step"]
    if not steps or steps[0].get("step") != 1 or steps[0].get("c_pos_mean") != 0.0 or steps[0].get("c_neg_mean") != 0.0:
        return False  # the driver stops on a step-1 c_r != 0; its step-1 record must show the exact zeros
    off = run["offline"]
    vals = [off["train_true"][k] for k in ("D", "P", "N")] + [off["heldout"]["D"], off["heldout"]["p_signflip"]]
    if "train_labels" in off:
        vals.append(off["train_labels"]["D"])
    return fin(*vals)


def evaluate(x):
    """x: the numbers each criterion needs (None where missing). Returns criteria + decision row."""
    cr = {}
    cr["4"] = None if x.get("health_a1") is None or x.get("health_c1") is None else bool(x["health_a1"] and x["health_c1"])
    u, us, b1 = x.get("upd_a1"), x.get("upd_a1_suite"), x.get("bstep1_a1")
    if fin(u, us, b1) and us > 0:
        cr["3"] = (1.0 / UPD_X <= u / us <= UPD_X) and (BSTEP[0] <= b1 <= BSTEP[1])
    else:
        cr["3"] = None
    D, P, N, cown = x.get("D_a1"), x.get("P_a1"), x.get("N_a1"), x.get("Down_c1")
    cr["WS"] = (D <= WS_D or cown <= 0.0) if fin(D, cown) else None
    cr["UD"] = (max(abs(D), abs(P), abs(N)) < UD_MAX or cown < UD_C_OWN) if fin(D, P, N, cown) else None
    pc = x.get("p_ho_c1")
    cr["V4b"] = (pc <= P_MAX) if fin(pc) else None
    pa, da, dc = x.get("p_ho_a1"), x.get("Dho_a1"), x.get("Dho_c1")
    cr["2"] = (pa <= P_MAX and da > dc) if fin(pa, da, dc) else None
    dA, p1 = x.get("D_a"), x.get("p_paired_train")
    if not fin(D, dA):
        cr["1"] = None
    elif D <= dA:
        cr["1"] = "FALSE"
    elif not fin(p1):
        cr["1"] = None
    else:
        cr["1"] = "TRUE" if p1 <= P_MAX else "INCONCLUSIVE"
    if cr["4"] is not True:
        row = 1
    elif cr["3"] is not True:
        row = 2
    elif cr["WS"] is None:
        row = "UNDECIDABLE"
    elif cr["WS"]:
        row = 3
    elif cr["UD"] is None:
        row = "UNDECIDABLE"
    elif cr["UD"]:
        row = 4
    elif cr["V4b"] is None:
        row = "UNDECIDABLE"
    elif cr["V4b"]:
        row = 5
    elif cr["2"] is None:
        row = "UNDECIDABLE"
    elif cr["2"]:
        row = 6
    elif cr["1"] is None:
        row = "UNDECIDABLE"
    else:
        row = {"FALSE": 7, "TRUE": 8, "INCONCLUSIVE": 9}[cr["1"]]
    return {"criteria": cr, "row": row}


def stability(log, lr):
    """PLAN_C1_DOSE v2 4 (+B3) S1-S3 on one run's step records -> (TRUE ok / FALSE violated / None missing, detail).
    S1 every loss / grad finite; S2 grad_t <= 20 x median of the FINITE grad norms of steps 1-3 (< 2 finite -> S1
    fails), > 50% of steps clipped -> fail; S3 per B tensor and step t: ||B_t - B_0||_F <= 3 t lr sqrt(numel) and
    max|B_t| <= 3 t lr."""
    steps = [e for e in (log or []) if e.get("event") == "step"]
    if not steps or not fin(lr):
        return None, "no steps / lr"
    for e in steps:
        if not fin(e.get("loss"), e.get("grad_norm")):
            return False, f"S1: step {e.get('step')} non-finite loss/grad"
    g13 = [e["grad_norm"] for e in steps if e.get("step") in (1, 2, 3) and fin(e.get("grad_norm"))]
    if len(g13) < 2:
        return False, "S1: < 2 finite grad norms in steps 1-3"
    ref = sorted(g13)[len(g13) // 2] if len(g13) % 2 else sum(sorted(g13)[len(g13) // 2 - 1:len(g13) // 2 + 1]) / 2
    for e in steps:
        if e["grad_norm"] > 20.0 * ref:
            return False, f"S2: step {e['step']} grad {e['grad_norm']:.3g} > 20 x {ref:.3g}"
    clipped = sum(bool(e.get("clip_fired")) for e in steps)
    if clipped * 2 > len(steps):
        return False, f"S2: {clipped}/{len(steps)} steps clipped (> 50%)"
    numel = {}
    for e in steps:
        numel.update(e.get("b_numel") or {})
    for e in steps:
        t = e["step"]
        bf, bm = e.get("b_fro"), e.get("b_maxabs")
        if bf is None or bm is None:
            return None, f"S3: step {t} lacks b_fro / b_maxabs"
        for k, v in bf.items():
            if k not in numel or not v <= 3.0 * t * lr * math.sqrt(numel[k]):
                return False, f"S3: step {t} {k} ||B||_F {v:.3g} > 3 t lr sqrt(n)"
        for k, v in bm.items():
            if not v <= 3.0 * t * lr:
                return False, f"S3: step {t} {k} max|B| {v:.3g} > 3 t lr"
    return True, f"ok (S2 ref {ref:.3g}, clipped {clipped}/{len(steps)})"


S4_RANGE = (0.5, 2.0)


def stability_inputs(a1, a1_log, c1, lr):
    """A3 trains in its calibration run (--a1-log) and is only READ in --a1 (the held-out eval dir, no steps)."""
    return stability(read_log(a1_log if a1_log else a1), lr), stability(read_log(c1), lr)


def evaluate_dose(x):
    """PLAN_C1_DOSE v2 table: #0 calibration STOP -> 4' -> 3' -> #2b stability -> #2c S4 dose gate -> WS -> UD (with S4 in
    v2.1 a UD fire is row #4: matched |c_r| dose but no class-aligned movement) -> V4b' -> 2' -> 1'."""
    base = evaluate(x)
    cr = dict(base["criteria"])
    cr["cal_stop"] = x.get("cal_stop")
    sa, sc = x.get("stab_a2"), x.get("stab_c2")
    cr["2b"] = None if sa is None or sc is None else bool(sa and sc)
    s4 = x.get("s4_ratio")
    cr["S4"] = (S4_RANGE[0] <= s4 <= S4_RANGE[1]) if fin(s4) else None
    if cr["cal_stop"] is None:
        row = "UNDECIDABLE"
    elif cr["cal_stop"]:
        row = 0
    elif cr["4"] is not True:
        row = 1
    elif cr["3"] is not True:
        row = 2
    elif cr["2b"] is None or cr["S4"] is None:
        row = "UNDECIDABLE"
    elif not cr["2b"]:
        row = "2b"
    elif not cr["S4"]:
        row = "2c"
    elif cr["WS"] is None:
        row = "UNDECIDABLE"
    elif cr["WS"]:
        row = 3
    elif cr["UD"] is None:
        row = "UNDECIDABLE"
    elif cr["UD"]:
        row = 4  # v2.1: matched |c_r| dose (S4 passed) but no class-aligned movement
    elif cr["V4b"] is None:
        row = "UNDECIDABLE"
    elif cr["V4b"]:
        row = 5
    elif cr["2"] is None:
        row = "UNDECIDABLE"
    elif cr["2"]:
        row = 6
    elif cr["1"] is None:
        row = "UNDECIDABLE"
    else:
        row = {"FALSE": 7, "TRUE": 8, "INCONCLUSIVE": 9}[cr["1"]]
    return {"criteria": cr, "row": row}


READING = {1: "4' FALSE/None: fix and re-run the screen; no reading", 2: "3' FALSE/None: update path suspect; no reading",
           3: "WS: implementation suspect; no reading", 4: "UD: dose-limited; no placement reading",
           5: "V4b': held-out test non-discriminating at these sites; STOP, re-specify (Jason)",
           6: "2' TRUE: screen-positive held-out contrast at expert sites; propose full c1 + comparator (Jason)",
           7: "1' FALSE, 2' FALSE: placement creates neither more train nor held-out contrast",
           8: "1' TRUE, 2' FALSE: train contrast up, no held-out contrast (memorisation-only)",
           9: "1' INCONCLUSIVE, 2' FALSE: no held-out contrast; train difference within task noise",
           "UNDECIDABLE": "an input a deciding criterion needs is missing or non-finite: no reading",
           0: "calibration STOP: no screen", "2b": "unstable at matched dose: no reading",
           "2c": "dose not matched at step 14 (S4 outside [0.5, 2]): no reading"}


def load_run(d, swapped=None):
    d = Path(d)
    off = json.loads((d / "offline.json").read_text()) if (d / "offline.json").exists() else None
    return {"offline": off, "log": read_log(d), "infra_stop": (d / "INFRA_STOP.json").exists()}


def paired_p(ma, mb):
    common = sorted(set(ma) & set(mb))
    if len(common) != len(ma) or len(common) != len(mb):
        return None, len(common)
    return OB.sign_flip_p([ma[t] - mb[t] for t in common]), len(common)


def heldout_task_d(off):
    by = {}
    for r in off["heldout_rows"]:
        by.setdefault(r["task"], []).append(r)
    return task_m(off["heldout_rows"])


# PLAN_C1_DOSE2 v2 B3: the pinned S4 denominators (the 0b offline arms' saved reads), by file sha
DOSE2_DENOM_SHA = {"A": "3a459f3ebdbbfe28883d0bcb6700e2d898e183bcc93faa9d02f65a0cadf0b6df",
                   "C": "afe379d473b942e7f55b5856b9d148e08f095e72260340c3b4004c0107606197"}


def absc(rows):
    # row-mean |c_r|: the SAME expression r0_train.train_only_read uses for rho14
    import numpy as np
    return float(np.mean([abs(r["c"]) for r in rows]))


def dose2_s4(a1_off, c1_off, A_dir, C_dir, cal14):
    # S4 on train (== rho14, asserted), held-out (A3 / A) and the C3 own-label proxy (C3 / C), with the pinned
    # denominators; missing or changed -> SystemExit before any reading
    import hashlib
    for k, d in (("A", A_dir), ("C", C_dir)):
        f = Path(d) / "offline.json"
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != DOSE2_DENOM_SHA[k]:
            raise SystemExit(f"S4 denominator {k} ({f}) missing or not the pinned sha {DOSE2_DENOM_SHA[k]}")
    A = json.loads((Path(A_dir) / "offline.json").read_text())
    C = json.loads((Path(C_dir) / "offline.json").read_text())
    train = absc(a1_off["train_rows"]) / absc(A["train_rows"])
    if train != cal14["rho14"]:
        raise SystemExit(f"S4 train {train!r} != the calibration's rho14 {cal14['rho14']!r} (must be identical)")
    return {"train": train, "heldout": absc(a1_off["heldout_rows"]) / absc(A["heldout_rows"]),
            "c_own": absc(c1_off["train_rows"]) / absc(C["train_rows"])}


def gather(a1, c1, A, C, suite, swapped, B=None, a1_log=None):
    import r0_train as R0
    ra1, rc1, rA, rC = load_run(a1), load_run(c1), load_run(A), load_run(C)
    if a1_log is not None:  # DOSE2: A3 trained in the calibration run; its reads come from the held-out eval
        la = load_run(a1_log)
        ra1 = {"offline": ra1["offline"], "log": la["log"], "infra_stop": la["infra_stop"] or ra1["infra_stop"]}
    x = {"health_a1": health(ra1), "health_c1": health(rc1), "upd_a1": upd12(ra1["log"]),
         "upd_a1_suite": upd12(read_log(suite)), "bstep1_a1": bstep1(ra1["log"])}
    rep = {}
    if ra1["offline"] and rC["offline"] and rA["offline"] and rc1["offline"]:
        agg_a1 = R0.offline_aggregate(ra1["offline"]["train_rows"], ra1["offline"]["heldout_rows"], set())
        agg_c1 = R0.offline_aggregate(rc1["offline"]["train_rows"], rc1["offline"]["heldout_rows"], swapped)
        agg_A = R0.offline_aggregate(rA["offline"]["train_rows"], rA["offline"]["heldout_rows"], set())
        agg_C = R0.offline_aggregate(rC["offline"]["train_rows"], rC["offline"]["heldout_rows"], swapped)
        t = agg_a1["train_true"]
        x.update(D_a1=t["D"], P_a1=t["P"], N_a1=t["N"], Down_c1=agg_c1["train_labels"]["D"],
                 p_ho_c1=agg_c1["heldout"]["p_signflip"], p_ho_a1=agg_a1["heldout"]["p_signflip"],
                 Dho_a1=agg_a1["heldout"]["D"], Dho_c1=agg_c1["heldout"]["D"], D_a=agg_A["train_true"]["D"])
        p1, n1 = paired_p(task_m(ra1["offline"]["train_rows"]), task_m(rA["offline"]["train_rows"]))
        x["p_paired_train"], rep["paired_train_tasks"] = p1, n1
        rep["paired_train_method"] = "exact one-sided sign-flip (r0b_objective.sign_flip_p, meet-in-the-middle > 20)"
        ph, nh = paired_p(heldout_task_d(ra1["offline"]), heldout_task_d(rA["offline"]))
        rep["paired_heldout_p_A1_minus_A"], rep["paired_heldout_tasks"] = ph, nh

        def absc(rows):
            return sum(abs(r["c"]) for r in rows) / len(rows)
        rep["dose_code_absc_train_A1_over_A"] = absc(ra1["offline"]["train_rows"]) / absc(rA["offline"]["train_rows"])
        rep["dose_code_absc_heldout_A1_over_A"] = absc(ra1["offline"]["heldout_rows"]) / absc(rA["offline"]["heldout_rows"])
        rep["dose_note"] = "row-mean |c_r| (code-span mean log-ratio) proxy: the 0b arms saved per-row c_r, not per-token |dlogpi|"
        rep["P_A1_over_A"] = t["P"] / agg_A["train_true"]["P"]
        rep["Down_C1_over_C"] = agg_c1["train_labels"]["D"] / agg_C["train_labels"]["D"]
        if B is not None and load_run(B)["offline"]:
            rB = load_run(B)
            rep["D_A1_vs_D_B"] = {"D_A1": t["D"], "D_B": R0.offline_aggregate(rB["offline"]["train_rows"],
                                                                            rB["offline"]["heldout_rows"], set())["train_true"]["D"]}
    return x, rep


def main():
    ap = argparse.ArgumentParser()
    for k in ("a1", "c1", "a", "c", "suite", "armc", "data"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--b", default=None)
    ap.add_argument("--calibration", default=None, help="PLAN_C1_DOSE: c1_dose_calibrate output -> the dose table")
    ap.add_argument("--dose2-cal14", default=None, help="DOSE2: the chosen run's calibrate14.json")
    ap.add_argument("--a1-log", default=None, help="DOSE2: the chosen calibration run dir (A3's training log)")
    a = ap.parse_args()
    import c1_reproduce_0b_offline as G9
    x, rep = gather(a.a1, a.c1, a.a, a.c, a.suite, G9.swapped_tasks(a.armc, a.data), a.b, a.a1_log)
    if a.calibration:
        cal = json.loads(Path(a.calibration).read_text())
        x["cal_stop"] = cal.get("decision") != "LR"
        lr = cal.get("lr")
        (x["stab_a2"], rep["stab_a2"]), (x["stab_c2"], rep["stab_c2"]) = stability_inputs(a.a1, a.a1_log, a.c1, lr)
        x["s4_ratio"] = rep.get("dose_code_absc_train_A1_over_A")
        if a.dose2_cal14:
            cal14 = json.loads(Path(a.dose2_cal14).read_text())
            s4 = dose2_s4(load_run(a.a1)["offline"], load_run(a.c1)["offline"], a.a, a.c, cal14)
            rep["s4_dose2"] = s4
            rep["k"] = lr / 1e-4
            rep["dose_statement"] = ("matched at step 14 on train rows (rho14); 1' is dose-matched by selection "
                                     "(direction, not magnitude); C3 inherits A3's lr")
            x["s4_ratio"] = s4["train"] if all(S4_RANGE[0] <= v <= S4_RANGE[1] for v in s4.values()) else -1.0
        ev = evaluate_dose(x)
    else:
        ev = evaluate(x)
    reading = READING[ev["row"]]
    if a.calibration and ev["row"] == 4:
        reading = "UD at matched dose (v2.1): matched |c_r| dose, but no class-aligned movement"
    out = {"row": ev["row"], "reading": reading, "criteria": ev["criteria"], "inputs": x, "report_only": rep,
           "rules": {"WS_D": WS_D, "UD_MAX": UD_MAX, "UD_C_OWN": UD_C_OWN, "P_MAX": P_MAX, "UPD_X": UPD_X, "BSTEP": BSTEP}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
