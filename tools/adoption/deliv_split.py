import json, sys
import numpy as np
for run in sys.argv[1:]:
    d = json.load(open(run + "/delivery.json"))
    print(run.split("/")[-1], d["state"], "decided_on", d["decided_on"])
    cl = {}
    for r in d["rows"]:
        k = "pos" if r["role"] == "pos" else "neg:" + str(r["neg_class"])
        cl.setdefault(k, []).append(r)
    cl["neg:all"] = [r for r in d["rows"] if r["role"] == "neg"]
    for k, v in sorted(cl.items()):
        m = lambda f: np.mean([r[f] for r in v])
        print(f"  {k:18s} n={len(v):3d} code {m('dbar_code'):+.4f} trained {m('dbar_trained'):+.4f} full {m('dbar_full'):+.4f} code>0 {np.mean([r['dbar_code'] > 0 for r in v]):.2f}")
    print("  agg:", {k: round(v, 5) for k, v in d.items() if k.startswith("dbar")})
