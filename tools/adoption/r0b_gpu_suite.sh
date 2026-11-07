#!/bin/bash
# Round-0b GPU validations on the M5 Max (PLAN_ROUND0B_v3.1 6.2 #11 + 8(b) + 3.4 calibration), under ONE gpu-lock hold,
# run inside a held foreground ssh with HUP ignored. Outside the pinned tree; nothing is deleted; fresh output dir.
set -uo pipefail
H=~/kforge-mlxtrainer; A=$H/adoption; T=$H/tree-r0b; PY=$H/.venv/bin/python; SM=$A/r0smoke; F=$H/r0data-frozen
O=$A/r0b-gpu-$(date +%H%M%S); mkdir -p $O; SUM=$O/summary.txt
export MLX_METAL_GPU_ARCH=applegpu_g16s
note() { echo "$(date '+%F %T') $*" | tee -a $SUM; }
note "tree $(cat $T/BUILD_STAMP.json)"
cd $T
COMMON="--pack $H/pack-subset --entries $H/ref-view --base-identity tools/base_identity_stq175.json --producer dsv41-cpu --val-binding d7b4a235b6c32f98851e295068f812573ca912cdbf5ea7b45df1940887ad1640 --train-bindings /Volumes/Mover/model-work/kforge-prefix-cache/round0/train_bindings.json --rank 64 --alpha 128 --lr 1e-4 --groups-per-step 4 --rows-per-pass 2 --mlx-cache-limit-gb 8"
F1ARGS="--data $SM/r0smoke.rows.jsonl --val $SM/r0smoke-val.rows.jsonl --init $SM/init.safetensors --seed 1031 --neg-row-hinge 0.025 --pos-anchor 0.01 --pos-anchor-weight 1.0 --neg-code-span --neg-mask-spans --delivery-pos-min 0.02 --delivery-neg-max -0.015 --undosed-max 0.005 --delivery-span trained --displacement-every 8 --max-epochs 1 --max-steps 2 --eval-every 1 --delivery-groups 1"
IPOARGS="--data $SM/r0smoke.rows.jsonl --val $SM/r0smoke-val.rows.jsonl --init $SM/init.safetensors --seed 1031 --objective ipo_code --displacement-every 8 --max-epochs 1 --max-steps 2 --eval-every 1"
tools/with_gpu_lock.sh r0b-gpu -- /bin/bash -c "
  set -uo pipefail
  # (1) in-trainer cache cap: F1 (GAW) through the r0b pin with --mlx-cache-limit-gb 8 vs the F1 checkpoints
  $PY tools/r0_train.py $COMMON $F1ARGS --out $O/f1-r0b > $O/f1-r0b.log 2>&1; echo \"f1-r0b rc=\$?\" >> $SUM
  $PY $A/compare_r0smoke.py $SM/run-m5max $O/f1-r0b > $O/f1-r0b-compare.json 2>> $O/f1-r0b.log; echo \"f1 cache-cap compare rc=\$? (0 = IDENTICAL)\" >> $SUM
  # (2)+(3) ipo_code on real entries, 2 steps, twice: runtime coupling on every row + 2-run bitwise determinism
  $PY tools/r0_train.py $COMMON $IPOARGS --out $O/ipo-a > $O/ipo-a.log 2>&1; echo \"ipo-a rc=\$?\" >> $SUM
  $PY tools/r0_train.py $COMMON $IPOARGS --out $O/ipo-b > $O/ipo-b.log 2>&1; echo \"ipo-b rc=\$?\" >> $SUM
  # (4) FD on the new loss + 8(b) at the r0-main-2 export
  $PY $A/r0b_fd_gpu.py --tree $T --pack $H/pack-subset --entries $H/ref-view --data $F/round0.rows.jsonl --ref-dir $H/r0-ref --adapter $H/runs/r0-main-2/export --delivery $H/runs/r0-main-2/delivery.json --groups 2 --out $O/fd8b.json > $O/fd8b.log 2>&1; echo \"fd8b rc=\$?\" >> $SUM
  # (5) known-null calibration (3.4): r0-main-2 ckpt 17 / 34, step-0 val reference at B = 0 from r0-main-init
  $PY tools/r0b_calibrate.py --pack $H/pack-subset --entries $H/ref-view --val $F/round0-val.rows.jsonl --val-guard-tasks $F/round0-val-twinfree-tasks.txt --init $H/runs/r0-main-init.safetensors --ckpt $H/runs/r0-main-2/ckpt/step-000017,$H/runs/r0-main-2/ckpt/step-000034 --out $O/calibration.json > $O/calibration.log 2>&1; echo \"calibration rc=\$?\" >> $SUM
" >> $SUM 2>&1
$PY - "$O" <<'PYEOF' >> $SUM 2>&1
import json, sys
from pathlib import Path
from safetensors.numpy import load_file
o = Path(sys.argv[1])
for run in ("ipo-a", "ipo-b"):
    st = [json.loads(l) for l in open(o / run / "log.jsonl") if '"event": "step"' in l]
    print(run, "steps", len(st), "coupled_rows", [e["coupled_rows"] for e in st], "loss", [e["loss"] for e in st])
same = True
for s in ("step-000001", "step-000002"):
    for f in ("adapter/adapter.safetensors", "optimizer.safetensors"):
        A, B = load_file(str(o / "ipo-a/ckpt" / s / f)), load_file(str(o / "ipo-b/ckpt" / s / f))
        same &= sorted(A) == sorted(B) and all(A[k].tobytes() == B[k].tobytes() for k in A)
print("ipo 2-run bitwise determinism:", same)
PYEOF
note "R0B GPU SUITE DONE -> $O"
