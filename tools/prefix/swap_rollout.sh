#!/bin/bash
# Roll one host's dsv41-cpu training producer over to the exact MLX decode path (coordinator 2026-10-31 17:10):
#  1. wait until the host's current loop has exited (touch its STOP file first; the switch happens between groups)
#  2. produce ONE group with --decode mlx into the real out dir
#  3. spot check: re-run 2 of that group's rows with the OLD torch decode into a scratch dir; require byte identity
#     (state sha256) for both
#  4. identical -> continue the loop with --decode mlx; different -> log FAIL and continue with the old torch path
# Never edits a running script; never deletes entries (scratch dir is left for the record).
# Env: JOB OUT KEYS GROUP RUN_ID PY_OLD PY_NEW DRIVER_OLD DRIVER_NEW LOCK(path|none) NICE SRC ARGS (common driver args)
set -euo pipefail
: "${JOB:?}" "${OUT:?}" "${KEYS:?}" "${GROUP:?}" "${RUN_ID:?}" "${PY_OLD:?}" "${PY_NEW:?}" "${DRIVER_OLD:?}"
: "${DRIVER_NEW:?}" "${LOCK:?}" "${NICE:?}" "${SRC:?}" "${ARGS:?}"
log() { echo "$(date '+%F %T') [swap_rollout $JOB] $*"; }
run() { if [ "$LOCK" = none ]; then nice -n "$NICE" "$@"; else "$LOCK" "prefix-$JOB-swap" -- nice -n "$NICE" "$@"; fi; }
while pgrep -f "produce_loop.sh $JOB" >/dev/null; do sleep 15; done
log "loop idle; first group on the MLX decode path"
rc=0
# shellcheck disable=SC2086
run "$PY_NEW" "$DRIVER_NEW" $ARGS --keys "$KEYS" --out "$OUT" --group "$GROUP" --decode mlx --max-groups 1 \
  --run-id "$RUN_ID" || rc=$?
if [ "$rc" -eq 3 ]; then log "nothing left to produce"; exit 0; fi
[ "$rc" -eq 0 ] || { log "first MLX-path group failed rc=$rc; stopping (no fallback run)"; exit "$rc"; }
last=$(grep -h "group [0-9]*:" "$OUT/produce-$RUN_ID.log" | tail -1)
keys=$(echo "$last" | sed -n 's/.* keys \([^ ]*\).*/\1/p' | tr ',' '\n' | head -2)
[ "$(echo "$keys" | grep -c .)" -eq 2 ] || { log "could not read 2 keys from: $last"; exit 1; }
echo "$keys" > "spot_keys_$JOB.txt"
log "spot check (old torch decode) on $(echo $keys | tr '\n' ' ')"
spot="${OUT}_spotcheck_torch"
# shellcheck disable=SC2086
run "$PY_OLD" "$DRIVER_OLD" $ARGS --keys "spot_keys_$JOB.txt" --out "$spot" --group 2 --run-id "spot-$RUN_ID"
verdict=$("$PY_NEW" - "$OUT" "$spot" "$SRC" "spot_keys_$JOB.txt" <<'PY'
import json, sys
from pathlib import Path
out, spot, src, kf = sys.argv[1:5]
same = []
for e in sorted(Path(spot).glob("*/entry.json")):
    a = json.loads(e.read_text())
    b = json.loads((Path(out) / e.parent.name / "entry.json").read_text())
    same.append(a["sha256"] == b["sha256"] and a["binding_sha256"] == b["binding_sha256"])
print("IDENTICAL" if len(same) == 2 and all(same) else f"DIFFERENT {same}")
PY
)
log "spot check: $verdict"
rm -f "STOP.$JOB"
if [ "$verdict" = IDENTICAL ]; then
  PY="$PY_NEW" DRIVER="$DRIVER_NEW" LOCK="$LOCK" NICE="$NICE" exec ./produce_loop.sh "$JOB" -- $ARGS --keys "$KEYS" \
    --out "$OUT" --group "$GROUP" --decode mlx --run-id "$RUN_ID"
fi
log "SPOT CHECK FAILED: continuing on the old torch path"
PY="$PY_OLD" DRIVER="$DRIVER_OLD" LOCK="$LOCK" NICE="$NICE" exec ./produce_loop.sh "$JOB" -- $ARGS --keys "$KEYS" \
  --out "$OUT" --group "$GROUP" --run-id "$RUN_ID"
