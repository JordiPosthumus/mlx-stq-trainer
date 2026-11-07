#!/bin/bash
# External low-free watcher (coordinator: never inside the pinned code). Watches a job's process (the with_gpu_lock
# wrapper, a process-group leader): if system free memory (memory_pressure) stays < MIN_FREE % for HOLD s, it sends
# SIGTERM to that pid (with_gpu_lock's trap stops the whole group and releases the lock). Swap bursts alone never trip.
# Exits when the watched pid is gone. Usage: lowfree_watch.sh <pid> [min_free_pct=8] [hold_s=10] [log]
set -uo pipefail
pid="${1:?pid}"; MIN="${2:-8}"; HOLD="${3:-10}"; LOG="${4:-/dev/stderr}"
case "$pid$MIN$HOLD" in *[!0-9]*) echo "numeric args only" >&2; exit 2 ;; esac
low_since=""
echo "$(date '+%F %T') lowfree_watch: pid $pid, trip if free < ${MIN}% for ${HOLD}s" >> "$LOG"
while kill -0 "$pid" 2>/dev/null; do
  free="$(memory_pressure 2>/dev/null | tail -1 | awk '{gsub("%","",$NF); print $NF}')"
  case "$free" in '' | *[!0-9]*) free=100 ;; esac
  now=$(date +%s)
  if [ "$free" -lt "$MIN" ]; then
    [ -n "$low_since" ] || low_since=$now
    if [ $((now - low_since)) -ge "$HOLD" ]; then
      echo "$(date '+%F %T') lowfree_watch TRIP: free ${free}% < ${MIN}% for $((now - low_since))s -> SIGTERM $pid" >> "$LOG"
      kill -TERM "$pid" 2>/dev/null || true
      exit 0
    fi
  else
    low_since=""
  fi
  sleep 2
done
echo "$(date '+%F %T') lowfree_watch: pid $pid exited" >> "$LOG"
