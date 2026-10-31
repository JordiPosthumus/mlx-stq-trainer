#!/bin/bash
# Run one GPU job under the host's shared gpu-lock without ever stranding the host (review F6):
# - the owner name carries this wrapper's pid (kforge-mlxtrainer-<job>-pid<PID>) and a sidecar records the job's
#   process group ($SIDE/<owner>.pgid), so a dead holder can be identified;
# - while waiting (not only once before acquiring), a holder that is OURS (our prefix) is broken and logged only when
#   its wrapper pid is gone AND its job process group is empty (a SIGKILLed wrapper can orphan the job); locks held by
#   live processes or by others are never touched;
# - the job runs in its own process group (perl setsid); EXIT/INT/TERM kill that group (TERM, then KILL after 5 s),
#   abandon a pending ticket, and release the lock only if we are the recorded holder.
#   tools/with_gpu_lock.sh <job-id> -- <command> [args...]
set -euo pipefail
L="$HOME/experiments/sushi/scripts/gpu-lock.sh"
PREFIX="kforge-mlxtrainer"
POLL="${GPU_LOCK_POLL_S:-5}"
SIDE="$HOME/kforge-mlxtrainer/locks"
job="${1:?usage: with_gpu_lock.sh <job-id> -- cmd...}"; shift
[ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "no command" >&2; exit 2; }
owner="$PREFIX-$job-pid$$"
mkdir -p "$SIDE"
log() { echo "$(date '+%F %T') [with_gpu_lock $owner] $*" >&2; }
holder_name() { /bin/bash "$L" status | head -1 | awk '{print $1}' || true; }

last_seen=""
break_if_dead_ours() {
  local holder hp pg alive
  holder="$(holder_name)"
  case "$holder" in "$PREFIX"-*-pid*) ;; *) return 0 ;; esac
  [ "$holder" = "$owner" ] && return 0
  hp="${holder##*-pid}"
  case "$hp" in '' | *[!0-9]*) return 0 ;; esac
  pg="$(cat "$SIDE/$holder.pgid" 2>/dev/null || true)"
  alive=0
  kill -0 "$hp" 2>/dev/null && alive=1
  case "$pg" in '' | *[!0-9]*) ;; *) pgrep -g "$pg" >/dev/null 2>&1 && alive=1 ;; esac
  if [ "$alive" = 0 ]; then
    log "breaking dead holder $holder (pid $hp gone, pgid ${pg:-none} empty)"
    /bin/bash "$L" break "$holder" || true
    rm -f "$SIDE/$holder.pgid"
  elif [ "$holder" != "$last_seen" ]; then
    log "holder $holder is alive; waiting"
  fi
  last_seen="$holder"
}

child=0
acq=0
cleanup() {
  rc=$?
  trap - EXIT INT TERM
  if [ "$acq" -gt 0 ]; then kill "$acq" 2>/dev/null || true; fi
  if [ "$child" -gt 0 ] && kill -0 "$child" 2>/dev/null; then
    kill -TERM -- "-$child" 2>/dev/null || true
    for _ in 1 2 3 4 5; do pgrep -g "$child" >/dev/null 2>&1 || break; sleep 1; done
    kill -KILL -- "-$child" 2>/dev/null || true
  fi
  if [ "$(holder_name)" = "$owner" ]; then /bin/bash "$L" release "$owner" 2>/dev/null || true; fi
  rm -f "$SIDE/$owner.pgid"
  exit "$rc"
}
trap cleanup EXIT INT TERM

break_if_dead_ours
/bin/bash "$L" acquire "$owner" >/dev/null &
acq=$!
while kill -0 "$acq" 2>/dev/null; do
  sleep "$POLL"
  kill -0 "$acq" 2>/dev/null && break_if_dead_ours
done
arc=0
wait "$acq" || arc=$?
acq=0
[ "$arc" = 0 ] && [ "$(holder_name)" = "$owner" ] || { log "acquire failed (rc $arc)"; exit 1; }
log "acquired; load1 $(sysctl -n vm.loadavg | awk '{print $2}')"
perl -e 'use POSIX; POSIX::setsid(); exec @ARGV' "$@" &
child=$!
echo "$child" > "$SIDE/$owner.pgid"
rc=0
wait "$child" || rc=$?
log "job exit $rc"
exit "$rc"
