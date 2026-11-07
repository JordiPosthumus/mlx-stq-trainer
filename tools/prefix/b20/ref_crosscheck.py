"""PLAN_B20 s14.10 (REVIEW2 code F9): the B20 pilot's step-0 references (boundary-20 entries -> frozen L20 -> L21-39,
scale 0) vs the round-0 references (boundary-36 entries -> L36-39) on the held-out rows both cover (same row_id).
Pre-registered bars: >= 100 overlapping rows; pooled Pearson r of per-token log-probs >= 0.95; median over rows of the
mean |delta log-prob| <= 0.10 nats/token; Pearson r of the per-row mean log-prob >= 0.98.
  ref_crosscheck.py <m5 host> <b20 ref dir on the m5> <r0 ref dir on the m5>"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
host, a, b = sys.argv[1:4]
tmp = Path(tempfile.mkdtemp(prefix="refx-"))
for name, d in (("b20", a), ("r0", b)):
    (tmp / name).mkdir()
    subprocess.run(["rsync", "-a", "--include", "*.npy", "--exclude", "*", f"{host}:{d}/", str(tmp / name) + "/"], check=True)
ids = sorted({p.stem for p in (tmp / "b20").glob("*.npy")} & {p.stem for p in (tmp / "r0").glob("*.npy")})
xs, ys, mad, mx, my = [], [], [], [], []
for i in ids:
    x = np.load(tmp / "b20" / f"{i}.npy").astype(np.float64); y = np.load(tmp / "r0" / f"{i}.npy").astype(np.float64)
    if x.shape != y.shape:
        print(json.dumps({"shape_mismatch": i, "b20": list(x.shape), "r0": list(y.shape)})); continue
    xs.append(x); ys.append(y); mad.append(float(np.abs(x - y).mean())); mx.append(x.mean()); my.append(y.mean())
X, Y = np.concatenate(xs), np.concatenate(ys)
res = {"rows": len(xs), "tokens": int(X.size), "pooled_r": float(np.corrcoef(X, Y)[0, 1]),
       "median_row_mean_abs_dlogp": float(np.median(mad)), "p90_row_mean_abs_dlogp": float(np.percentile(mad, 90)),
       "row_mean_r": float(np.corrcoef(mx, my)[0, 1]), "mean_dlogp": float((X - Y).mean())}
ok = res["rows"] >= 100 and res["pooled_r"] >= 0.95 and res["median_row_mean_abs_dlogp"] <= 0.10 and res["row_mean_r"] >= 0.98
print(json.dumps(res))
print(("PASS " if ok else "FAIL ") + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in res.items()}))
sys.exit(0 if ok else 1)
