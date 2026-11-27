#!/bin/bash
# Repair-pilot fast-path exactness driver (bash 3.2). Runs ON the M5, from this tree (deploy it as its own tree first;
# never on the Studio GPU). One GPU job per variant, each under tools/with_gpu_lock.sh and the job's own hard deadline
# (tools/rt_fastpath_check.py Guard). Order: off_a (OFF reference) -> off_b (OFF vs OFF) -> combined (the B20_FASTPATH
# combined flag set vs OFF) -> trainer_round (INFO: the same step in the trainer rounding) -> if combined is not
# byte-identical and BISECT=1: every item alone vs OFF. Every job runs the PILOT config (wq_a/wq_b/wo_b r16 a32, no
# shexp, no comp_wkv, sft_full) with --lora-round $LORA_ROUND (default sushi) on the first $ROWS rows of the RT data's
# data-seed-1031 permutation. The result is $OUT/RT_FASTPATH (exit 0 = OFF vs OFF and combined byte-identical, 3 = not
# passed, 2 = setup / job error).
#
# Safety: DRY_RUN=1 (default) prints every command and runs nothing. A job starts only when the gpu-lock is free with an
# empty queue AND available memory (vm_stat free + inactive + speculative + purgeable) is >= NEED_OFF_GB / NEED_FAST_GB.
# While a job runs the driver samples memory every 15 s into $OUT/<job>.mem and touches the job's abort file (the job
# exits by itself, rc 75) when available memory drops below FLOOR_GB or another gpu-lock user is waiting. Nothing is
# killed or deleted; results are never overwritten (a fresh $OUT per run).
#
#   cd ~/kforge-mlxtrainer/tree-rtfast && PACK=... ENTRIES=... DATA=... DATA_SHA=... BIND=... \
#       DRY_RUN=0 nohup /bin/bash tools/rt_fastpath_driver.sh > rtfast.out 2>&1 < /dev/null &
set -euo pipefail
TREE="$(cd "$(dirname "$0")/.." && pwd)"
H="${H:-$HOME/kforge-mlxtrainer}"
PY="${PY:-$H/.venv/bin/python}"
PACK="${PACK:?PACK = the 40-layer pack view}"
ENTRIES="${ENTRIES:?ENTRIES = boundary-20 entry root(s), comma-separated}"
DATA="${DATA:?DATA = rt.rows.jsonl (repair_t2 rows)}"
DATA_SHA="${DATA_SHA:?DATA_SHA = sha256 of DATA}"
BIND="${BIND:?BIND = train_bindings json for the entries}"
ADAPTER="${ADAPTER:-}"            # empty = the synthetic pilot adapter (init_lora A, B ~ N(0, 2e-3))
ROWS="${ROWS:-4}"
LORA_ROUND="${LORA_ROUND:-sushi}"
DRY_RUN="${DRY_RUN:-1}"
INFO_TRAINER="${INFO_TRAINER:-1}"
BISECT="${BISECT:-1}"
NEED_OFF_GB="${NEED_OFF_GB:-60}"
NEED_FAST_GB="${NEED_FAST_GB:-100}"
FLOOR_GB="${FLOOR_GB:-6}"
JOB_DEADLINE_S="${JOB_DEADLINE_S:-2400}"
MAX_WAIT_S="${MAX_WAIT_S:-43200}"
POLL_S="${POLL_S:-60}"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${OUT:-/Volumes/Mover/model-work/rtfast/run-$STAMP}"
RES="$OUT/res"
LOG="$OUT/driver.log"
LOCK="$HOME/experiments/sushi/scripts/gpu-lock.sh"
ITEMS="rpp4 prefetch lazy_decode expert_f32 spec_batch compile expert_cache"

case "$LORA_ROUND" in trainer | sushi) ;; *) echo "LORA_ROUND must be trainer or sushi" >&2; exit 2 ;; esac
for v in ROWS NEED_OFF_GB NEED_FAST_GB FLOOR_GB JOB_DEADLINE_S MAX_WAIT_S POLL_S; do
  eval "x=\${$v}"
  case "$x" in '' | *[!0-9]*) echo "$v must be a non-negative integer (got '$x')" >&2; exit 2 ;; esac
done
if [ "$DRY_RUN" != 0 ]; then
  OUT="${OUT}.dryrun"; RES="$OUT/res"; LOG="/dev/stderr"
else
  if [ -e "$OUT" ]; then echo "$OUT exists (never reused)" >&2; exit 2; fi
  mkdir -p "$RES"
fi
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
die() { log "STOP: $*"; echo "STOP: $*" >&2; exit 2; }

# ---- inputs
if [ "$DRY_RUN" = 0 ]; then
  [ -x "$PY" ] || die "no python at $PY"
  [ -d "$PACK" ] || die "no pack view at $PACK"
  [ -s "$DATA" ] && [ -s "$DATA.meta.json" ] || die "no $DATA (+ .meta.json)"
  [ -s "$BIND" ] || die "no bindings $BIND"
  [ -z "$ADAPTER" ] || [ -s "$ADAPTER/adapter.safetensors" ] || die "no adapter at $ADAPTER"
  [ -x "$LOCK" ] || [ -f "$LOCK" ] || die "no gpu-lock at $LOCK"
  got="$(shasum -a 256 "$DATA" | awk '{print $1}')"
  case "$got" in *[!0-9a-f]* | "") die "could not hash $DATA ('$got')" ;; esac
  [ "${#got}" = 64 ] && [ "$got" = "$DATA_SHA" ] || die "DATA sha $got != DATA_SHA $DATA_SHA"
fi

avail_gb() {  # available memory in whole GB (free + inactive + speculative + purgeable pages); prints an integer
  local v
  v="$(vm_stat | awk '/page size of/ {ps=$8} /^Pages (free|inactive|speculative|purgeable):/ {gsub("\\.","",$NF); n+=$NF}
        END {if (ps == 0) ps = 16384; printf "%d\n", n * ps / 1e9}')"
  case "$v" in '' | *[!0-9]*) echo 0 ;; *) echo "$v" ;; esac
}
swap_used() { sysctl -n vm.swapusage 2>/dev/null | awk '{print $6}' || true; }
lock_status() { /bin/bash "$LOCK" status 2>/dev/null || echo "UNKNOWN"; }
lock_idle() {  # 0 = lock free and queue empty
  local st first rest
  st="$(lock_status)"
  first="$(printf '%s\n' "$st" | head -1)"
  rest="$(printf '%s\n' "$st" | sed -n '2,$p' | grep -v '^[[:space:]]*$' || true)"
  [ "$first" = "free" ] || { WHY="lock: $first"; return 1; }
  [ -z "$rest" ] || { WHY="queue: $(printf '%s' "$rest" | tr '\n' ';')"; return 1; }
  return 0
}
others_waiting() {  # 0 = a gpu-lock user other than this driver's jobs holds or waits while ours is in flight
  local st
  st="$(lock_status)"
  [ "$st" = "UNKNOWN" ] && return 1
  printf '%s\n' "$st" | grep -v '^[[:space:]]*$' | grep -v '^free$' | grep -v "mlxtrainer-rtfast-" >/dev/null 2>&1
}
wait_ready() {  # wait_ready <need GB>: 0 = start now; 1 = gave up after MAX_WAIT_S
  local need="$1" w=0 a
  while :; do
    a="$(avail_gb)"
    if lock_idle; then
      if [ "$a" -ge "$need" ]; then return 0; fi
      WHY="available memory ${a} GB < ${need} GB"
    fi
    if [ $((w % 1800)) -lt "$POLL_S" ]; then log "waiting: $WHY"; fi
    sleep "$POLL_S"; w=$((w + POLL_S))
    [ "$w" -lt "$MAX_WAIT_S" ] || return 1
  done
}

# run_job <name> <need GB> [extra args...]: one variant under the gpu-lock; never fails the script
run_job() {
  local name="$1" need="$2"; shift 2
  local jid="rtfast-$name-$STAMP" ab="$OUT/abort.$name" sp rc t0 aborted=0 a
  local cmd=(env MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh "$jid" -- "$PY" tools/rt_fastpath_check.py run
             --pack "$PACK" --entries "$ENTRIES" --data "$DATA" --data-sha "$DATA_SHA" --train-bindings "$BIND"
             --out-dir "$RES" --variant "$name" --rows "$ROWS" --abort-file "$ab" --deadline-s "$JOB_DEADLINE_S"
             --prewarm "$@")
  [ -z "$ADAPTER" ] || cmd+=(--adapter "$ADAPTER")
  if [ "$DRY_RUN" != 0 ]; then
    printf 'DRY_RUN job %s (needs %s GB available):' "$name" "$need" >&2
    printf ' %q' "${cmd[@]}" >&2
    printf '\n' >&2
    return 0
  fi
  wait_ready "$need" || { log "job $name: no idle M5 with ${need} GB within ${MAX_WAIT_S} s; skipped"; return 0; }
  log "job $name: start ($jid; available $(avail_gb) GB, swap $(swap_used))"
  t0=$(date +%s)
  ( cd "$TREE" && exec "${cmd[@]}" ) > "$OUT/$name.out" 2>&1 < /dev/null &
  sp=$!
  while kill -0 "$sp" 2>/dev/null; do
    sleep 15
    a="$(avail_gb)"
    echo "$(date '+%F %T') avail_gb $a swap $(swap_used)" >> "$OUT/$name.mem"
    if [ "$aborted" = 0 ]; then
      if [ "$a" -lt "$FLOOR_GB" ]; then log "job $name: available ${a} GB < FLOOR_GB ${FLOOR_GB} -> abort file"; touch "$ab"; aborted=1
      elif others_waiting; then log "job $name: another gpu-lock user is waiting -> abort file (yield)"; touch "$ab"; aborted=1
      fi
    fi
  done
  rc=0; wait "$sp" || rc=$?
  log "job $name: rc $rc, $(( $(date +%s) - t0 )) s, aborted=$aborted; $(tail -1 "$OUT/$name.out" | cut -c1-300)"
  return 0
}

byte_identical() {  # byte_identical <variant>: prints True / False / missing
  "$PY" -c 'import json, sys
try:
    print(json.load(open(sys.argv[1]))["record"]["vs_ref"]["byte_identical"])
except Exception:
    print("missing")' "$RES/$1/result.json" 2>/dev/null || echo missing
}

log "start pid $$ tree $TREE out $OUT rows $ROWS lora_round $LORA_ROUND adapter '${ADAPTER:-synthetic}' dry_run $DRY_RUN"
run_job off_a "$NEED_OFF_GB" --lora-round "$LORA_ROUND"
if [ "$DRY_RUN" = 0 ] && [ ! -s "$RES/off_a/result.json" ]; then die "no OFF reference (see $OUT/off_a.out)"; fi
REF=(--ref-dir "$RES/off_a")
run_job off_b "$NEED_OFF_GB" --lora-round "$LORA_ROUND" "${REF[@]}"
run_job combined "$NEED_FAST_GB" --lora-round "$LORA_ROUND" "${REF[@]}"
if [ "$INFO_TRAINER" = 1 ] && [ "$LORA_ROUND" = sushi ]; then
  run_job trainer_round "$NEED_OFF_GB" --lora-round trainer "${REF[@]}"
fi
if [ "$DRY_RUN" = 0 ] && [ "$BISECT" = 1 ] && [ "$(byte_identical combined)" != True ]; then
  log "combined not byte-identical ($(byte_identical combined)): every item alone"
  for v in $ITEMS; do
    case "$v" in expert_cache | rpp4) need="$NEED_FAST_GB" ;; *) need="$NEED_OFF_GB" ;; esac
    run_job "$v" "$need" --lora-round "$LORA_ROUND" "${REF[@]}"
  done
fi
if [ "$DRY_RUN" != 0 ]; then
  echo "DRY_RUN compare: $PY tools/rt_fastpath_check.py compare --results $RES --marker $OUT/RT_FASTPATH --json-out $OUT/rt_fastpath.json" >&2
  exit 0
fi
rc=0
( cd "$TREE" && "$PY" tools/rt_fastpath_check.py compare --results "$RES" --marker "$OUT/RT_FASTPATH" \
    --json-out "$OUT/rt_fastpath.json" --note "results: $RES, log $LOG" ) >> "$LOG" 2>&1 || rc=$?
log "done: compare rc $rc (0 = PASS, 3 = not passed); marker $OUT/RT_FASTPATH"
exit "$rc"
