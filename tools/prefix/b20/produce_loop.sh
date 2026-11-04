#!/bin/bash
# One dsv41-cpu group per process, so the host gpu-lock (P12) is released between groups and load is checked before
# each group (shared hosts). Stops when the driver exits 3 (all assigned rows exist) or on any other failure.
# GROUP_FILE (default ./GROUP.<job-id>, optional): a file holding the group size, re-read before every group (last --group wins in argparse).
# Touch $STOP (default ./STOP.<job-id>) to stop cleanly after the current group.
#   PY=venv/bin/python DRIVER=cpu_spec_produce.py LOCK=/path/with_gpu_lock.sh|none NICE=10 LOAD_MAX=0 \
#     produce_loop.sh <job-id> -- <driver args...>
set -euo pipefail
job="${1:?job}"; shift
[ "${1:-}" = "--" ] && shift
PY="${PY:?}"; DRIVER="${DRIVER:?}"; LOCK="${LOCK:-none}"; NICE="${NICE:-10}"; LOAD_MAX="${LOAD_MAX:-0}"
STOP="${STOP:-./STOP.$job}"
GROUP_FILE="${GROUP_FILE:-./GROUP.$job}"
log() { echo "$(date '+%F %T') [produce_loop $job] $*"; }
attempt=0
while :; do
  if [ -e "$STOP" ]; then log "stop file $STOP present; exiting"; exit 0; fi
  if [ "$LOAD_MAX" != "0" ]; then
    while :; do
      l1="$(sysctl -n vm.loadavg | awk '{print $2}')"
      awk -v l="$l1" -v m="$LOAD_MAX" 'BEGIN{exit !(l <= m)}' && break
      log "load1 $l1 > $LOAD_MAX; waiting 300s"
      sleep 300
    done
  fi
  extra=()
  if [ -n "${GROUP_FILE:-}" ] && [ -s "$GROUP_FILE" ]; then
    g="$(tr -d ' \n' < "$GROUP_FILE")"
    case "$g" in '' | *[!0-9]*) log "ignoring bad GROUP_FILE content '$g'" ;; *) extra=(--group "$g") ;; esac
  fi
  log "group start load1 $(sysctl -n vm.loadavg | awk '{print $2}') ${extra[*]:-}"
  attempt=$((attempt + 1))
  rc=0
  if [ "$LOCK" = "none" ]; then
    nice -n "$NICE" "$PY" "$DRIVER" --max-groups 1 "$@" ${extra[@]+"${extra[@]}"} || rc=$?
  else
    "$LOCK" "prefix-$job" --attempt "$attempt" -- nice -n "$NICE" "$PY" "$DRIVER" --max-groups 1 "$@" ${extra[@]+"${extra[@]}"} || rc=$?
  fi
  if [ "$rc" -eq 3 ]; then log "all assigned rows exist"; exit 0; fi
  if [ "$rc" -ne 0 ]; then log "driver failed rc=$rc; stopping"; exit "$rc"; fi
done
