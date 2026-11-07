#!/bin/bash
# Gate for using tree-ref (main, MemGuard) references in the pinned run (round-0 agent condition): tree-ref's
# r0_reference on (a) the 20 F1-smoke rows and (b) the 3 option-B rows must be BITWISE identical to the PINNED
# dcdd272 references for the same rows (smoke run ref/, adoption xchip-ref). Runs under the M5 gpu-lock. Fresh dirs.
set -euo pipefail
H="$HOME/kforge-mlxtrainer"; PY="$H/.venv/bin/python"; O="$H/adoption/refident-$(date +%H%M%S)"
mkdir -p "$O"
cd "$H/tree-ref"
cat BUILD_STAMP.json > "$O/tree-ref.stamp"
MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh r0ref-ident -- /bin/bash -c "
  set -euo pipefail
  $PY tools/r0_reference.py --pack $H/pack-subset --entries $H/ref-view --data $H/adoption/r0smoke/r0smoke.rows.jsonl --ref-dir $O/smoke
  $PY tools/r0_reference.py --pack $H/pack-subset --entries $H/optB/entries --data $H/optB/r0data/round0.rows.jsonl --ref-dir $O/optb
" > "$O/run.log" 2>&1
"$PY" - "$O" <<'PYEOF'
import glob, json, os, sys
o = sys.argv[1]
H = os.path.expanduser("~/kforge-mlxtrainer")
pairs = [("smoke", f"{H}/adoption/r0smoke/run-m5max/ref"), ("optb", f"{H}/adoption/run-20261031-202020/xchip-ref")]
res = {}
for name, pin in pairs:
    pinf = sorted(glob.glob(f"{pin}/*.npy"))
    same, diff, missing = 0, [], []
    for f in pinf:
        g = f"{o}/{name}/{os.path.basename(f)}"
        if not os.path.exists(g):
            missing.append(os.path.basename(f)); continue
        if open(f, "rb").read()[128:] == open(g, "rb").read()[128:] and open(f, "rb").read() == open(g, "rb").read():
            same += 1
        else:
            diff.append(os.path.basename(f))
    gits = sorted({json.load(open(s)).get("trainer_git") if isinstance(json.load(open(s)).get("trainer_git"), str)
                   else json.dumps(json.load(open(s)).get("trainer_git")) for s in glob.glob(f"{o}/{name}/*.json")})
    res[name] = {"pinned_rows": len(pinf), "byte_identical": same, "differ": diff, "missing": missing, "sidecar_trainer_git": gits}
res["ALL_IDENTICAL"] = all(v["byte_identical"] == v["pinned_rows"] and v["pinned_rows"] > 0 for v in res.values() if isinstance(v, dict))
print(json.dumps(res, indent=1))
json.dump(res, open(f"{o}/RESULT.json", "w"), indent=1)
PYEOF
