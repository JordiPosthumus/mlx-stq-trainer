#!/bin/bash
# Contingency proof on the M5 Max: the F1 smoke (same 20 rows, shared init b6fc5e65..., same args) THROUGH
# r0_cachelimit.py (cap ${R0_MLX_CACHE_LIMIT_GB:-8} GB), compared bitwise with the unwrapped M5 Max F1 run at steps 1+2.
# Run inside a held foreground ssh with HUP ignored. Fresh run dir; never deletes.
set -uo pipefail
H=~/kforge-mlxtrainer; A=$H/adoption; SM=$A/r0smoke; PY=$H/.venv/bin/python; TS=$(date +%H%M%S)
RUN=$SM/run-m5max-wrapped-$TS; LOG=$A/f1-m5-wrapped-$TS.log
export MLX_METAL_GPU_ARCH=applegpu_g16s R0_MLX_CACHE_LIMIT_GB=${R0_MLX_CACHE_LIMIT_GB:-8}
echo "$(date +%T) F1 M5 wrapped, cap ${R0_MLX_CACHE_LIMIT_GB} GB; pin $(cat $H/tree-r0pin/BUILD_STAMP.json); wrapper $(shasum -a 256 $A/r0_cachelimit.py | cut -c1-16)" | tee -a $LOG
cd $H/tree-r0pin
tools/with_gpu_lock.sh f1-m5-wrapped -- $PY $A/r0_cachelimit.py $H/tree-r0pin/tools/r0_train.py --pack $H/pack-subset \
  --entries $H/ref-view --data $SM/r0smoke.rows.jsonl --val $SM/r0smoke-val.rows.jsonl --base-identity tools/base_identity_stq175.json \
  --init $SM/init.safetensors --seed 1031 --rank 64 --alpha 128 --lr 1e-4 --groups-per-step 4 --neg-row-hinge 0.025 \
  --pos-anchor 0.01 --pos-anchor-weight 1.0 --neg-code-span --neg-mask-spans --delivery-pos-min 0.02 --delivery-neg-max -0.015 \
  --undosed-max 0.005 --delivery-span trained --displacement-every 8 --rows-per-pass 2 --max-epochs 1 --max-steps 2 \
  --eval-every 1 --delivery-groups 1 --producer dsv41-cpu --val-binding d7b4a235b6c32f98851e295068f812573ca912cdbf5ea7b45df1940887ad1640 \
  --train-bindings /Volumes/Mover/model-work/kforge-prefix-cache/round0/train_bindings.json --out $RUN >> $LOG 2>&1
rc=$?
echo "$(date +%T) r0_train rc=$rc" | tee -a $LOG
grep -m1 r0_cachelimit $LOG | cut -c1-200
$PY $A/compare_r0smoke.py $SM/run-m5max $RUN > $A/F1_M5_WRAPPED_RESULT-$TS.json 2>> $LOG
rc=$?
case "$rc" in 0) v="IDENTICAL (steps 1+2, every tensor + Adam m/v + t + refs + loss terms)";; 1) v="DIFFERENT";; 2) v="INCOMPLETE: NOT a verdict";; *) v="COMPARE CRASHED (rc $rc): NOT a verdict";; esac
echo "$(date +%T) F1 M5 compare rc=$rc [wrapped, cap ${R0_MLX_CACHE_LIMIT_GB} GB]: $v" | tee -a $LOG
