#!/usr/bin/env python3
"""Compare two B20 read files (heldout-step-NNNNNN.json, inline or off-path) under the PLAN_B20 section-13.3
pre-registered tolerance; A is the reference (the M5 inline read), B the candidate (the off-path read).

  python tools/b20_compare_reads.py A.json B.json [--out compare.json]

PASS iff all of:
  - the same step and the same held-out rows (by row index i) and ddiff pairs (pos, neg);
  - per held-out row |c_B - c_A| <= 2e-3 (classic code-span c from 'rows') and |c_diff_B - c_diff_A| <= 2e-3
    (the diff-masked mean of each pair's positive / negative from 'ddiff_pairs': c_diff_pos / c_diff_neg,
    per pair side);
  - held-out D, held-out D_diff, train D_diff and the train masked-NLL drop: |B - A| <= 0.10 * |A| + 5e-4 and the same
    sign (a step-0 read has no masked-NLL drop: then both must lack it);
  - the same DOSE zone (train.dose_zone).
Prints the JSON result, then one line 'PASS' or 'FAIL: <reasons>'; exit 0 on PASS, 1 on FAIL. Standard library only.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROW_TOL = 2e-3
REL_TOL, ABS_TOL = 0.10, 5e-4


def _sign(x):
    return (x > 0) - (x < 0)


def _scalars(rd):
    tr = rd.get("train") or {}
    return {"heldout_D": (rd.get("heldout") or {}).get("D"), "heldout_D_diff": (rd.get("ddiff") or {}).get("D_diff"),
            "train_D_diff": tr.get("train_D_diff"), "masked_nll_drop": tr.get("masked_nll_drop")}


def _row_c_diff(rd):
    out = {}
    for p in rd.get("ddiff_pairs") or []:
        out[(int(p["pos"]), int(p["neg"]))] = (float(p["c_diff_pos"]), float(p["c_diff_neg"]))
    return out


def compare(A, B):
    fails, res = [], {"step": [A.get("step"), B.get("step")]}
    if A.get("step") != B.get("step"):
        fails.append(f"step {A.get('step')} != {B.get('step')}")
    ra = {int(r["i"]): float(r["c"]) for r in A.get("rows") or []}
    rb = {int(r["i"]): float(r["c"]) for r in B.get("rows") or []}
    if not ra or set(ra) != set(rb):
        fails.append(f"held-out rows differ ({len(ra)} vs {len(rb)}; {len(set(ra) ^ set(rb))} not shared)")
    dc = {i: abs(rb[i] - ra[i]) for i in sorted(set(ra) & set(rb))}
    bad_c = sorted(i for i, v in dc.items() if not v <= ROW_TOL)
    pa, pb = _row_c_diff(A), _row_c_diff(B)
    if not pa or set(pa) != set(pb):
        fails.append(f"ddiff pairs differ ({len(pa)} vs {len(pb)})")
    dcd = {}  # per pair side (a positive with several negatives has one diff mask per pair)
    for k in sorted(set(pa) & set(pb)):
        dcd[f"pos{k[0]}/neg{k[1]}:pos"] = abs(pb[k][0] - pa[k][0])
        dcd[f"pos{k[0]}/neg{k[1]}:neg"] = abs(pb[k][1] - pa[k][1])
    bad_cd = sorted(i for i, v in dcd.items() if not v <= ROW_TOL)
    res["rows"] = {"n": len(dc), "max_abs_dc": max(dc.values()) if dc else None, "over_tol_c": bad_c,
                   "n_c_diff": len(dcd), "max_abs_dc_diff": max(dcd.values()) if dcd else None,
                   "over_tol_c_diff": bad_cd, "tol": ROW_TOL}
    if bad_c:
        fails.append(f"{len(bad_c)} held-out rows |dc| > {ROW_TOL} (first {bad_c[:5]})")
    if bad_cd:
        fails.append(f"{len(bad_cd)} held-out rows |dc_diff| > {ROW_TOL} (first {bad_cd[:5]})")
    sa, sb = _scalars(A), _scalars(B)
    res["scalars"] = {}
    for k in sa:
        x, y = sa[k], sb[k]
        if k == "masked_nll_drop" and x is None and y is None and A.get("step") == 0:
            res["scalars"][k] = {"A": None, "B": None, "ok": True, "note": "step 0: no drop"}
            continue
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y)):
            res["scalars"][k] = {"A": x, "B": y, "ok": False}
            fails.append(f"{k}: not finite in both ({x}, {y})")
            continue
        tol = REL_TOL * abs(x) + ABS_TOL
        ok_mag, ok_sign = abs(y - x) <= tol, _sign(x) == _sign(y)
        res["scalars"][k] = {"A": x, "B": y, "abs_diff": abs(y - x), "tol": tol, "within": ok_mag,
                             "same_sign": ok_sign, "ok": ok_mag and ok_sign}
        if not ok_mag:
            fails.append(f"{k}: |{y} - {x}| = {abs(y - x):.3g} > {tol:.3g}")
        if not ok_sign:
            fails.append(f"{k}: sign {_sign(x)} vs {_sign(y)}")
    za, zb = (A.get("train") or {}).get("dose_zone"), (B.get("train") or {}).get("dose_zone")
    res["dose_zone"] = {"A": za, "B": zb, "ok": za is not None and za == zb}
    if not res["dose_zone"]["ok"]:
        fails.append(f"dose zone {za} vs {zb}")
    res["B_offpath"] = {k: B.get(k) for k in ("offpath", "reader_host", "reader_chip")}
    res["fails"] = fails
    res["verdict"] = "PASS" if not fails else "FAIL"
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="reference read (the M5 inline heldout-step-NNNNNN.json)")
    ap.add_argument("b", help="candidate read (the off-path heldout-step-NNNNNN.json)")
    ap.add_argument("--out", default=None, help="also write the JSON result here")
    x = ap.parse_args(argv)
    A, B = json.loads(Path(x.a).read_text()), json.loads(Path(x.b).read_text())
    res = dict(compare(A, B), a=str(x.a), b=str(x.b))
    text = json.dumps(res, indent=1)
    if x.out:
        Path(x.out).write_text(text + "\n")
    print(text)
    print("PASS" if res["verdict"] == "PASS" else "FAIL: " + "; ".join(res["fails"]), flush=True)
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
