#!/bin/bash
# Pre-GO checks for the MAIN arm on the M5 Max (round-0 agent's list). Read-only apart from its own report file.
# Run as: ssh m5 "trap '' HUP; /bin/bash m5_prego.sh"  (the same no-nohup context as the launch)
set -uo pipefail
H=~/kforge-mlxtrainer; PY=$H/.venv/bin/python; F=$H/r0data-frozen; ROOT=/Volumes/Mover/model-work/kforge-prefix-cache/round0
R=$H/adoption/prego-$(date +%H%M%S); mkdir -p $R
echo "== BUILD_STAMP"; cat $H/tree-r0pin/BUILD_STAMP.json
echo "== frozen + twin-free shas"; (cd $F && shasum -a 256 round0.rows.jsonl round0.rows.jsonl.meta.json round0-val.rows.jsonl round0-val.rows.jsonl.meta.json round0.summary.json round0-val-twinfree-tasks.txt)
echo "== refs (pinned, M5 Max)"
$PY - <<PYEOF
import json, glob, hashlib, sys
sys.path.insert(0, "$H/tree-r0pin/src")
from exl3_mlx import stqtrain as T
rows = [json.loads(l) for l in open("$F/round0.rows.jsonl") if l.strip()]
have = bad = 0; gits = {}; chips = {}
for r in rows:
    rid = hashlib.sha256((T.tokens_hex(r["input_ids"]) + f":{int(r['loss_start'])}").encode()).hexdigest()[:20]
    try:
        sc = json.load(open(f"$H/r0-ref/{rid}.json")); have += 1
        gits[sc.get("trainer_git")] = gits.get(sc.get("trainer_git"), 0) + 1
        chips[sc.get("chip")] = chips.get(sc.get("chip"), 0) + 1
    except FileNotFoundError:
        bad += 1
print(json.dumps({"train_rows": len(rows), "train_refs": have, "missing": bad, "trainer_git": gits, "chip": chips}))
PYEOF
echo "== power preflight"; (cd $H/tree-r0pin && $PY -c "import sys; sys.path.insert(0,'tools'); import power; r=power.record(); print(r, 'preflight:', power.preflight(r) or 'OK')")
echo "== lock / sushi"; /bin/bash $H/adoption/m5_idle.sh
echo "== disk"; df -h ~ | tail -1
echo "== full-read entry preflight (raw root, with_gpu_lock, same context as the launch)"
cd $H/tree-r0pin && tools/with_gpu_lock.sh r0-prego -- $PY $H/adoption/r0_entry_preflight.py $ROOT $F $R/entry_preflight.json 2>&1 | tail -2
echo "entry preflight rc=${PIPESTATUS[0]}"
