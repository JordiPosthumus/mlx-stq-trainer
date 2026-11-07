"""PLAN_B20 s14.14 (reporting only): D and D_diff by negative class (compile_error / incorrect / slow / any other class
present) crossed with the frozen idiom split (all 40 / 32 non-idiom / 8 idiom), from one heldout-step-*.json.
Task-level, as the probe's neg_class split: a task's class value = mean over its pairs of that class of (pos - neg);
then the task-equal mean, t = mean/SE, one-sided sign-flip p. Writes <file>.classsplit.json and prints one line.
  classsplit.py <heldout-step-N.json> <idiom_tasks.json>"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.home() / "experiments/mlx-stq-trainer-r1sft/tools"))
import r0b_objective as OB
f = Path(sys.argv[1]); r = json.loads(f.read_text())
idiom = set(json.loads(Path(sys.argv[2]).read_text())["idiom_tasks"])
rows = r["heldout"].get("rows") or r.get("rows") or []
pos = {x["task"]: x for x in rows if x["role"] == "pos"}
D, DD = {}, {}
for x in rows:
    if x["role"] != "neg" or x["task"] not in pos:
        continue
    D.setdefault(x.get("neg_class") or "unknown", {}).setdefault(x["task"], []).append(pos[x["task"]]["c"] - x["c"])
for p in r.get("ddiff_pairs") or (r.get("ddiff") or {}).get("pairs_detail") or []:
    DD.setdefault(p.get("neg_class") or "unknown", {}).setdefault(p["task"], []).append(p["pair_D_diff"])


def stat(byt, keep):
    v = [float(np.mean(x)) for t, x in sorted(byt.items()) if keep(t)]
    if not v:
        return {"n_tasks": 0}
    ub, se = OB.upper_bound(v) if len(v) > 1 else (float("nan"), float("nan"))
    m = float(np.mean(v))
    return {"mean": m, "t": m / se if se and se > 0 else float("nan"), "p": OB.sign_flip_p(v), "n_tasks": len(v)}


sets = {"all": lambda t: True, "non_idiom_32": lambda t: t not in idiom, "idiom_8": lambda t: t in idiom}
out = {"file": str(f), "D": {c: {s: stat(b, k) for s, k in sets.items()} for c, b in sorted(D.items())},
       "D_diff": {c: {s: stat(b, k) for s, k in sets.items()} for c, b in sorted(DD.items())}}
(f.parent / (f.stem + ".classsplit.json")).write_text(json.dumps(out, indent=1))
fmt = lambda x: f"{x['mean']:+.4f}(t{x['t']:.2f},n{x['n_tasks']})" if x.get("n_tasks") else "n/a"
print(f.name + " | " + " | ".join(f"{m} {c}: all {fmt(v['all'])} 32 {fmt(v['non_idiom_32'])} 8 {fmt(v['idiom_8'])}"
                                   for m, blk in (("D_diff", out["D_diff"]), ("D", out["D"])) for c, v in blk.items()))
