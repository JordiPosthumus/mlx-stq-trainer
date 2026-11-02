"""PLAN_C1_DOSE v2 section 3 (+ B2): the mechanical lr choice for A'' from step-1 doses, rho(lr) = M(lr) / M_A.
  grid ASCENDING 1e-4, 2e-4, 4e-4, 8e-4, 1.6e-3, 3.2e-3; after EACH point (logged before the next one runs):
   - rho(1e-4) > 1.25                      -> STOP "the step-1 metric does not capture the A' deficit"
   - rho below the previous point          -> STOP non-monotone (checked before any selection)
   - 0.75 <= rho <= 1.25                   -> choose this lr (the smallest such)
   - rho > 1.25 after a point < 0.75       -> lr* = lr1 (lr2/lr1)^t, t = (1 - rho1) / (rho2 - rho1) (rho linear in
                                              log lr); measure rho(lr*) once: in [0.75, 1.25] and between rho1 and
                                              rho2 -> choose lr*, else STOP
   - grid exhausted, rho(3.2e-3) < 0.75    -> STOP "per-expert sites cannot reach 0.75x arm A's step-1 dose"
The chooser is a pure function over a measure(lr) callable (unit-tested); main() wires measure() to M5 calibration
runs launched through the guarded launcher and reads each run's calibrate.json.
  python tools/c1_dose_calibrate.py --m-a M_A --launch CMD_TEMPLATE --fetch CMD_TEMPLATE --log OUT.json"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys

GRID = (1e-4, 2e-4, 4e-4, 8e-4, 1.6e-3, 3.2e-3)
LO, HI = 0.75, 1.25


def choose(measure, grid=GRID, on_point=None):
    pts = []

    def rec(lr, rho, kind="grid"):
        p = {"lr": lr, "rho": rho, "kind": kind}
        pts.append(p)
        if on_point:
            on_point(p, pts)
        return p

    prev = None
    for lr in grid:
        rho = measure(lr)
        rec(lr, rho)
        if rho is None or not math.isfinite(rho):
            return {"decision": "STOP", "reason": f"rho({lr}) not finite", "points": pts}
        if prev is None and rho > HI:
            return {"decision": "STOP", "reason": "rho(1e-4) > 1.25: the step-1 metric does not capture the A' deficit",
                    "points": pts}
        if prev is not None and rho < prev["rho"]:
            return {"decision": "STOP", "reason": f"non-monotone: rho({lr}) {rho} < rho({prev['lr']}) {prev['rho']}",
                    "points": pts}
        if LO <= rho <= HI:
            return {"decision": "LR", "lr": lr, "rho": rho, "points": pts}
        if rho > HI:  # prev < LO by the checks above: bracket
            t = (1.0 - prev["rho"]) / (rho - prev["rho"])
            lr_star = prev["lr"] * (lr / prev["lr"]) ** t
            rs = measure(lr_star)
            rec(lr_star, rs, "interpolated")
            if rs is not None and math.isfinite(rs) and LO <= rs <= HI and prev["rho"] <= rs <= rho:
                return {"decision": "LR", "lr": lr_star, "rho": rs, "points": pts}
            return {"decision": "STOP", "reason": f"interpolated lr* {lr_star:.4g} gave rho {rs}", "points": pts}
        prev = {"lr": lr, "rho": rho}
    return {"decision": "STOP", "reason": f"rho({grid[-1]}) < 0.75: per-expert sites cannot reach 0.75x arm A's "
                                          f"step-1 dose at lr <= {grid[-1]}", "points": pts}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m-a", type=float, required=True, help="arm A's M on R_cal (the --round0b calibrate run)")
    ap.add_argument("--launch", required=True, help="shell template with {lr} and {tag}: runs one calibrate point "
                                                    "through the guarded launcher; exit 0 = run completed")
    ap.add_argument("--fetch", required=True, help="shell template with {tag}: prints that run's calibrate.json")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    if not (a.m_a > 0 and math.isfinite(a.m_a)):
        raise SystemExit(f"M_A {a.m_a} must be positive and finite")

    def measure(lr):
        tag = "c1-cal-" + f"{lr:.6g}".replace(".", "p").replace("-", "m")  # e.g. c1-cal-0p0004; operator template
        if subprocess.run(a.launch.format(lr=repr(lr), tag=tag), shell=True).returncode != 0:
            return None
        cal = json.loads(subprocess.run(a.fetch.format(tag=tag), shell=True, capture_output=True, text=True,
                                        check=True).stdout)
        return cal["M"] / a.m_a

    def on_point(p, pts):
        with open(a.log, "w") as f:
            json.dump({"m_a": a.m_a, "points": pts}, f, indent=1)

    res = choose(measure, on_point=on_point)
    res["m_a"] = a.m_a
    with open(a.log, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res))
    sys.exit(0 if res["decision"] == "LR" else 1)


if __name__ == "__main__":
    main()
