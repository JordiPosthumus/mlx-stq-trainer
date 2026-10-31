#!/bin/bash
# Run one GPU job under the host's shared gpu-lock without ever stranding the host (distributed-scoring review F6):
# - the owner name carries this wrapper's pid (kforge-mlxtrainer-<job>-pid<PID>), so a dead holder can be identified;
# - before acquiring, a holder that is OURS (our prefix) and whose pid is gone is broken and logged; locks held by live
#   processes or by others are never touched;
# - the job runs in its own process group (perl setsid); EXIT/INT/TERM kill that group and release the lock.
#   tools/with_gpu_lock.sh <job-id> -- <command> [args...]
set -euo pipefail
L="$HOME/experiments/sushi/scripts/gpu-lock.sh"
PREFIX="kforge-mlxtrainer"
job="${1:?usage: with_gpu_lock.sh <job-id> -- cmd...}"; shift
[ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "no command" >&2; exit 2; }
owner="$PREFIX-$job-pid$$"
log() { echo "$(date '+%F %T') [with_gpu_lock $owner] $*" >&2; }
holder="$(/bin/bash "$L" status | head -1 | awk '{print $1}')"
case "$holder" in
  "$PREFIX"-*-pid*)
    hp="${holder##*-pid}"
    case "$hp" in
      '' | *[!0-9]*) ;;
      *) if ! kill -0 "$hp" 2>/dev/null; then log "breaking dead holder $holder (pid $hp gone)"; /bin/bash "$L" break "$holder" || true; fi ;;
    esac ;;
esac
child=0
held=0
cleanup() {
  rc=$?
  trap - EXIT INT TERM
  if [ "$child" -gt 0 ] && kill -0 "$child" 2>/dev/null; then
    kill -TERM -- "-$child" 2>/dev/null || true
    for _ in 1 2 3 4 5; do kill -0 "$child" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$child" 2>/dev/null || true
  fi
  if [ "$held" = 1 ]; then /bin/bash "$L" release "$owner" 2>/dev/null || true; fi
  exit "$rc"
}
trap cleanup EXIT INT TERM
/bin/bash "$L" acquire "$owner" >/dev/null
held=1
log "acquired; load1 $(sysctl -n vm.loadavg | awk '{print $2}')"
perl -e 'use POSIX; POSIX::setsid(); exec @ARGV' "$@" &
child=$!
rc=0
wait "$child" || rc=$?
child=0
log "job exit $rc"
exit "$rc"
