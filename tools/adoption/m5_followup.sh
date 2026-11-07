#!/bin/bash
# M5 Max follow-up under ONE gpu-lock hold: (1) cross-chip training identity smoke, M5 Max side (F1); (2) the GPU pytest
# suite with --continue-on-collection-errors (12 legacy modules need mlx_lm/torch, absent from every trainer venv).
set -euo pipefail
H="$HOME/kforge-mlxtrainer"; T="$H/tree-r0pin"; PY="$H/.venv/bin/python"; SM="$H/adoption/r0smoke"; OUT="$1"
export MLX_METAL_GPU_ARCH=applegpu_g16s
export KFORGE_PACK="$HOME/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
export KFORGE_REFS="$HOME/kforge-parity/refs"
cd "$T"
rc=0
"$PY" tools/r0_train.py --pack "$H/pack-subset" --entries "$H/ref-view" --data "$SM/r0smoke.rows.jsonl" \
  --val "$SM/r0smoke-val.rows.jsonl" --base-identity tools/base_identity_stq175.json --init "$SM/init.safetensors" \
  --seed 1031 --rank 64 --alpha 128 --lr 1e-4 --groups-per-step 4 --neg-row-hinge 0.025 --pos-anchor 0.01 \
  --pos-anchor-weight 1.0 --neg-code-span --neg-mask-spans --delivery-pos-min 0.02 --delivery-neg-max -0.015 \
  --undosed-max 0.005 --delivery-span trained --displacement-every 8 --rows-per-pass 2 --max-epochs 1 --max-steps 2 \
  --eval-every 1 --delivery-groups 1 --producer dsv41-cpu \
  --val-binding d7b4a235b6c32f98851e295068f812573ca912cdbf5ea7b45df1940887ad1640 \
  --train-bindings /Volumes/Mover/model-work/kforge-prefix-cache/round0/train_bindings.json \
  --out "$SM/run-m5max" > "$OUT.smoke.log" 2>&1 || rc=$?
echo "$(date '+%F %T') smoke rc=$rc" >> "$OUT.summary"
rc=0
PYTHONPATH="$T/src" perl -e 'alarm 1800; exec @ARGV' "$PY" -m pytest -q -p no:cacheprovider -m "gpu and not legacy" \
  --continue-on-collection-errors tests > "$OUT.pytest_gpu.log" 2>&1 || rc=$?
echo "$(date '+%F %T') pytest_gpu rc=$rc" >> "$OUT.summary"
echo "$(date '+%F %T') FOLLOWUP DONE" >> "$OUT.summary"
