"""DOSE2 calibration point summary (the chooser's --fetch): rho14 from calibrate14.json, admissibility = S1-S3 over the
run's 14 steps (c1_offline_verdict.stability), the S2 ratio grad_norm(step 10) / median(finite steps 1-3), the step-14
adapter sha.  python tools/c1_dose2_point_summary.py RUN_DIR"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c1_offline_verdict as V  # noqa: E402

d = Path(sys.argv[1])
cal = json.loads((d / "calibrate14.json").read_text())
log = V.read_log(d)
ok, why = V.stability(log, cal["lr"])
st = {e["step"]: e for e in log if e.get("event") == "step"}
g13 = sorted(st[t]["grad_norm"] for t in (1, 2, 3) if t in st and V.fin(st[t]["grad_norm"]))
med = (g13[len(g13) // 2] if len(g13) % 2 else sum(g13[len(g13) // 2 - 1:len(g13) // 2 + 1]) / 2) if len(g13) >= 2 else None
r10 = st[10]["grad_norm"] / med if 10 in st and med else None
print(json.dumps({"rho14": cal["rho14"], "admissible": bool(ok), "stability": why, "s2_ratio_step10": r10,
                  "steps": len(st), "adapter_sha256": cal["adapter_sha256"], "ckpt": cal["ckpt"],
                  "clipped": sum(bool(e.get("clip_fired")) for e in st.values())}))
