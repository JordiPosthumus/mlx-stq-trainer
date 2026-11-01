"""PLAN_C1 v2 G9: the c1 tree's aggregation (r0_train.offline_aggregate over r0b_objective) and verdict helpers
(c1_offline_verdict) re-run on the SAVED 0b offline arms' per-row reads (runs/r0b-off-A / B / C offline.json + log.jsonl)
must reproduce the logged 0b values to 8 significant digits; also prints arm A's per-task train m_g (28 groups), the
comparator vector criterion 1' pairs against. Exit 0 iff every value matches.
  python tools/c1_reproduce_0b_offline.py --a DIR --b DIR --c DIR --armc SWAP.txt --data round0.rows.jsonl --out OUT.json"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

TREE = Path(__file__).resolve().parent
sys.path.insert(0, str(TREE.parent / "src"))
sys.path.insert(0, str(TREE))
import c1_offline_verdict as V  # noqa: E402
import r0_train as R0  # noqa: E402

# the 0b offline verdict (runs/r0b-offline-verdict.json, LOG 2026-11-01 14:20) to 8 significant digits
EXPECT = {"train_D_A": 0.011824466, "train_D_B": 0.013068074, "train_D_C_true": 0.00080100814,
          "heldout_D_A": -0.00023301508, "heldout_D_B": 0.00015592915, "heldout_D_C": -0.00084887236,
          "heldout_p_A": 0.67171760, "heldout_p_B": 0.43966461, "heldout_p_C": 0.74406641,
          "train_D_C_training_labels": 0.023117794, "upd_A": 0.58895725, "upd_B": 0.60938708}


def sig8(x, y):
    if x == y:
        return True
    return math.isfinite(x) and math.isfinite(y) and abs(x - y) <= 5e-9 * max(abs(x), abs(y), 1e-300) * 10


def swapped_tasks(swap_file, data):
    meta = json.loads(Path(str(data) + ".meta.json").read_text())
    meta = meta["rows"] if isinstance(meta, dict) else meta
    task_of = {int(m["group"]): m["task"] for m in meta}
    ids = [int(l.split("\t")[0]) for l in Path(swap_file).read_text().splitlines() if l.strip() and not l.startswith("#")]
    return {task_of[g] for g in ids}


def main():
    ap = argparse.ArgumentParser()
    for k in ("a", "b", "c", "armc", "data", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    sw = swapped_tasks(a.armc, a.data)
    got, saved = {}, {}
    for arm, d, swp in (("A", a.a, set()), ("B", a.b, set()), ("C", a.c, sw)):
        off = json.loads((Path(d) / "offline.json").read_text())
        rec = R0.offline_aggregate(off["train_rows"], off["heldout_rows"], swp)
        got[f"train_D_{arm}"] = rec["train_true"]["D"]
        got[f"heldout_D_{arm}"] = rec["heldout"]["D"]
        got[f"heldout_p_{arm}"] = rec["heldout"]["p_signflip"]
        saved[arm] = off
        if arm == "C":
            got["train_D_C_training_labels"] = rec["train_labels"]["D"]
            got["train_D_C_true"] = rec["train_true"]["D"]
        if arm == "A":
            got["m_g_A"] = V.task_m(off["train_rows"])
    for arm, d in (("A", a.a), ("B", a.b)):
        got[f"upd_{arm}"] = V.upd12(V.read_log(Path(d)))
    checks = {k: {"want_8sig": v, "got": got[k], "ok": sig8(got[k], v)} for k, v in EXPECT.items()}
    same_saved = {f"train_D_{x}": got[f"train_D_{x}"] == saved[x]["train_true"]["D"] for x in "ABC"}
    same_saved.update({f"heldout_p_{x}": got[f"heldout_p_{x}"] == saved[x]["heldout"]["p_signflip"] for x in "ABC"})
    out = {"checks": checks, "bitwise_vs_saved_offline_json": same_saved, "m_g_A": got["m_g_A"],
           "n_m_g_A": len(got["m_g_A"]), "swapped_tasks": sorted(sw),
           "PASS": all(c["ok"] for c in checks.values()) and all(same_saved.values()) and len(got["m_g_A"]) == 28}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "m_g_A"}, indent=1))
    sys.exit(0 if out["PASS"] else 1)


if __name__ == "__main__":
    main()
