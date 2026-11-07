"""PLAN_B20 s14.4 (REVIEW2 F4): the pilot's step-0 masked NLL per stratum on its train subset (log only).
  pilot_stratum_nll.py <local copy of the pilot run dir> <pilot rows file>"""
import json, sys
from pathlib import Path
import numpy as np
run, data = Path(sys.argv[1]), Path(sys.argv[2])
r0 = json.loads((run / "heldout-step-000000.json").read_text())
meta = json.loads(Path(str(data) + ".meta.json").read_text()); meta = meta["rows"] if isinstance(meta, dict) else meta
groups = []
for i, m in enumerate(meta):
    if not groups or meta[groups[-1][0]]["group"] != m["group"]: groups.append([i])
    else: groups[-1].append(i)
perm = np.random.default_rng(1031).permutation(len(groups)); pg = [groups[int(k)] for k in perm]
pick = sorted(np.random.default_rng(20261104).choice(len(pg), size=min(32, len(pg)), replace=False))
strata = [meta[pg[int(k)][0]]["stratum"] for k in pick]
v = r0["train"]["masked_nll"]["rows"]
out = {s: float(np.mean([x for x, t in zip(v, strata) if t == s])) for s in sorted(set(strata))} if len(v) == len(strata) else {"error": f"{len(v)} values vs {len(strata)} groups"}
print(json.dumps({"event": "pilot_step0_masked_nll_by_stratum", **out}))
