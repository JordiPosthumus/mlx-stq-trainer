"""PLAN_C1_DOSE2 v2 (B2): step-14-matched lr choice for A''' from full 14-step train-only runs.
  runs: 3e-4, 4.5e-4, 6e-4 ALWAYS (ascending); 8e-4 only if rho14(6e-4) < 0.75. Rules apply AFTER the last run:
   - non-finite rho -> that point is inadmissible (S1)
   - rho14 over EVERY finite point must be non-decreasing in lr, else STOP
   - rho14(3e-4) > 1.25 -> STOP (re-plan)
   - the smallest ADMISSIBLE lr with rho14 in [0.75, 1.25] is the candidate; any lr <= it failing S1-S3 -> STOP
   - no candidate: a bracket = two grid-ADJACENT points with rho_lo < 0.75 and rho_hi > 1.25, both admissible (upper
     inadmissible -> STOP; any lr <= upper failing -> STOP) -> lr* by log-log interpolation (log rho linear in log lr
     to rho = 1), run once with full logging + checkpoint: admissible and in band -> lr*, else STOP
   - otherwise STOP: every lr reaching rho14 >= 0.75 inadmissible / the ceiling gives rho14 < 0.75
measure(lr) -> {"rho14", "admissible", ...}; choose() is pure and unit-tested; main() runs points through a template.
  python tools/c1_dose2_calibrate.py --launch "…{lr} {tag}…" --fetch "…{tag}…" --log OUT.json"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys

GRID = (3e-4, 4.5e-4, 6e-4)
CEIL = 8e-4
LO, HI = 0.75, 1.25


def _fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def choose(measure, on_point=None):
    pts = []

    def run(lr, kind):
        m = dict(measure(lr))
        m.update(lr=lr, kind=kind)
        if not _fin(m.get("rho14")):
            m["admissible"] = False
        pts.append(m)
        if on_point:
            on_point(m, pts)
        return m

    for lr in GRID:
        run(lr, "grid")
    if _fin(pts[-1]["rho14"]) and pts[-1]["rho14"] < LO:
        run(CEIL, "ceiling")

    def stop(why):
        return {"decision": "STOP", "reason": why, "points": pts}
    fin = [p for p in pts if _fin(p["rho14"])]
    for a, b in zip(fin, fin[1:]):
        if b["rho14"] < a["rho14"]:
            return stop(f"non-monotone: rho14({b['lr']}) {b['rho14']:.4g} < rho14({a['lr']}) {a['rho14']:.4g}")
    if _fin(pts[0]["rho14"]) and pts[0]["rho14"] > HI:
        return stop("rho14(3e-4) > 1.25: the prediction is badly off; re-plan")
    cand = next((p for p in pts if p["admissible"] and LO <= p["rho14"] <= HI), None)
    if cand is not None:
        bad = [p["lr"] for p in pts if p["lr"] <= cand["lr"] and not p["admissible"]]
        if bad:
            return stop(f"an lr at or below the candidate {cand['lr']} fails S1-S3: {bad}")
        return {"decision": "LR", "lr": cand["lr"], "rho14": cand["rho14"], "points": pts}
    for a, b in zip(pts, pts[1:]):  # grid-adjacent (pts is in ascending run order)
        if _fin(a["rho14"]) and _fin(b["rho14"]) and a["rho14"] < LO and b["rho14"] > HI:
            if not b["admissible"]:
                return stop(f"bracket upper end {b['lr']} is inadmissible")
            bad = [p["lr"] for p in pts if p["lr"] <= b["lr"] and not p["admissible"]]
            if bad:
                return stop(f"an lr at or below the bracket's upper end fails S1-S3: {bad}")
            t = (0.0 - math.log(a["rho14"])) / (math.log(b["rho14"]) - math.log(a["rho14"]))
            ls = a["lr"] * (b["lr"] / a["lr"]) ** t
            m = run(ls, "interpolated")
            if m["admissible"] and _fin(m["rho14"]) and LO <= m["rho14"] <= HI:
                return {"decision": "LR", "lr": ls, "rho14": m["rho14"], "points": pts}
            return stop(f"interpolated lr* {ls:.4g}: rho14 {m['rho14']} admissible {m['admissible']}")
    if any(_fin(p["rho14"]) and p["rho14"] >= LO for p in pts):
        return stop("every lr reaching rho14 >= 0.75 is inadmissible (S1-S3)")
    return stop(f"the ceiling {CEIL} gives rho14 < 0.75")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--launch", required=True, help="shell template with {lr} {tag}: one train-only run; exit 0 = done")
    ap.add_argument("--fetch", required=True, help="shell template with {tag}: prints a JSON {rho14, admissible, ...}")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()

    def measure(lr):
        tag = "c1d2-cal-" + f"{lr:.6g}".replace(".", "p").replace("-", "m")
        rc = subprocess.run(a.launch.format(lr=repr(lr), tag=tag), shell=True).returncode  # operator template
        if rc == 5:  # the guard did not attach / took no samples: STOP the whole chain (never an inadmissible point)
            raise SystemExit(f"STOP: {tag}: the guard did not attach or took no samples")
        if rc != 0:
            return {"rho14": None, "admissible": False, "tag": tag, "launch_rc": rc}
        out = subprocess.run(a.fetch.format(tag=tag), shell=True, capture_output=True, text=True)
        try:
            m = json.loads(out.stdout)
        except json.JSONDecodeError:
            return {"rho14": None, "admissible": False, "tag": tag, "fetch_error": out.stderr[-300:]}
        m["tag"] = tag
        return m

    def on_point(p, pts):
        with open(a.log, "w") as f:
            json.dump({"points": pts}, f, indent=1)

    res = choose(measure, on_point=on_point)
    with open(a.log, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res))
    sys.exit(0 if res["decision"] == "LR" else 1)


if __name__ == "__main__":
    main()
