#!/bin/bash
# The inserted M5 slot (round-0 agent GO, 2026-11-01): (1) route-equality check tree-c1 vs tree-r0pin on 3 rows,
# (2) routing_dump smoke (2+2 rows), (3) the full L36-39 dump. Run INSIDE a held foreground ssh from the Studio.
# Read-only on tree-r0pin (PYTHONDONTWRITEBYTECODE: no __pycache__ written into the pinned tree), r0data-frozen, the
# cache and pack-subset. Writes only runs/routing-* . Stops at the first failure; a check DIFFERENT is reported but
# does not stop the dump (the numbers are then labelled "c1 code, not equal to the pin").
#   /bin/bash routing_slot.sh <stamp>
set -euo pipefail
trap '' HUP
S="${1:?stamp}"
K=~/kforge-mlxtrainer
A=$K/adoption
R=$K/runs/routing-$S
PY=$K/.venv/bin/python
ENT=/Volumes/Mover/model-work/kforge-prefix-cache/round0
FRO=$K/r0data-frozen
PACK=$K/pack-subset
export PYTHONDONTWRITEBYTECODE=1 MLX_METAL_GPU_ARCH=applegpu_g16s R0_MLX_CACHE_LIMIT_GB=8
[ -e "$R" ] && { echo "refusing: $R exists" >&2; exit 2; }
mkdir -p "$R"
cd $K/tree-c1
echo "$(date '+%F %T') slot start; tree-c1 $(cat $K/tree-c1/BUILD_STAMP.json)"
for spec in "r0pin zerob" "c1 zerob" "c1 empty"; do
  set -- $spec
  tools/with_gpu_lock.sh "routing-check-$1-$2" -- $PY $A/route_pin_check.py run "$K/tree-$1" "$2" "$R/check-$1-$2.npz" \
    "$PACK" "$ENT" "$FRO" > "$R/check-$1-$2.log" 2>&1 || { echo "check $1 $2 FAILED"; tail -5 "$R/check-$1-$2.log"; exit 1; }
  echo "$(date '+%F %T') check $1 $2 done"
done
crc=0
$PY $A/route_pin_check.py compare "$R/check-r0pin-zerob.npz" "$R/check-c1-zerob.npz" "$R/check-c1-empty.npz" \
  | tee "$R/check.verdict" || crc=$?
echo "check compare rc $crc"
for t in smoke full; do
  L=""
  [ "$t" = smoke ] && L="--limit 2"
  /bin/bash $A/r0_launch.sh "$R/$t.log" -- tools/with_gpu_lock.sh "routing-$t" -- $PY $A/r0_cachelimit.py \
    $K/tree-c1/tools/routing_dump.py --pack "$PACK" --entries "$ENT" --data $FRO/round0.rows.jsonl \
    --val $FRO/round0-val.rows.jsonl --summary $FRO/round0.summary.json --usage $PACK/expert_usage.json \
    --top-n 22 $L --out "$R/$t" &
  jp=$!
  sleep 5
  pyp="$(pgrep -f "routing_dump.py.*--out $R/$t" | head -1 || true)"
  if [ -n "$pyp" ]; then /bin/bash $A/memwatch_log.sh "$pyp" "$R/$t.memwatch" & fi
  wait "$jp" || { echo "$t FAILED"; exit 1; }
  echo "$(date '+%F %T') $t done"
done
echo "$(date '+%F %T') slot done; check rc $crc"
