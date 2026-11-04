#!/usr/bin/env python3
"""B20_PRODUCER_EQ gate (PLAN_B20 section 10): compare_entries.py result of the 3 smoke rows (Studio ref vs M5) under the
pre-registered 11-02 tolerance: h median <= 0.14 and p99 <= 1.04; kv0/kv1 median <= 0.15 (skipped when empty);
kv3 byte-equal on every row; same boundary (20) on both sides; h shape [1, S, 4, 5120]; kv2 empty.
  eq_gate.py result.json DIR_REF DIR_OTHER -> prints PASS/FAIL + reasons, exit 0/1"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.home() / "experiments/mlx-stq-trainer/src"))
from exl3_mlx.prefix.writer import load_safetensors  # noqa: E402

res = json.loads(Path(sys.argv[1]).read_text())
ref, oth = Path(sys.argv[2]), Path(sys.argv[3])
why = []
if res["common_rows"] < 3:
    why.append(f"common rows {res['common_rows']} < 3")
p = res["pooled"]
if res["identical_rows"] < res["common_rows"]:
    if not p["h"] or p["h"]["median"] > 0.14 or p["h"]["p99"] > 1.04:
        why.append(f"h {p['h']}")
    for k in ("kv0", "kv1"):
        if p[k] and p[k]["median"] > 0.15:
            why.append(f"{k} median {p[k]['median']}")
    for e, r in res["rows"].items():
        if not r.get("identical_state") and not r.get("kv3_equal", True):
            why.append(f"{e}: kv3 differs")
for d in ref.glob("*/entry.json"):
    e = d.parent.name
    o = oth / e / "entry.json"
    if not o.exists():
        continue
    a, b = json.loads(d.read_text()), json.loads(o.read_text())
    if a.get("boundary") != 20 or b.get("boundary") != 20:
        why.append(f"{e[:12]}: boundary {a.get('boundary')} / {b.get('boundary')} != 20")
    A = load_safetensors(d.parent / "state.safetensors")
    if A["h"].ndim != 4 or A["h"].shape[2:] != (4, 5120) or A["h"].shape[1] != a["key"]["shape"][1]:
        why.append(f"{e[:12]}: h shape {A['h'].shape}")
    if A["kv2"].size != 0:
        why.append(f"{e[:12]}: kv2 not empty {A['kv2'].shape}")
print(json.dumps({"verdict": "FAIL" if why else "PASS", "why": why, "common_rows": res["common_rows"],
                  "identical_rows": res["identical_rows"], "pooled": p}))
sys.exit(1 if why else 0)
