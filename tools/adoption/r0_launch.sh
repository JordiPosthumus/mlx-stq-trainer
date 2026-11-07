#!/bin/bash
# Round-0 launcher (coordinator 2026-11-01): run INSIDE a foreground ssh that the Studio holds open, so the launching
# session is alive when the job first opens its entries (TCC session-teardown race); HUP is ignored so a later
# disconnect does not stop the run. The job's stdout/stderr go to LOG; nothing is detached on this host.
#   ssh -o ServerAliveInterval=30 host "trap '' HUP; /bin/bash r0_launch.sh <log> [--lowfree] -- <cmd...>"
set -uo pipefail
trap '' HUP
LOG="${1:?log}"; shift
LOWFREE=0
if [ "${1:-}" = "--lowfree" ]; then LOWFREE=1; shift; fi
[ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "no command" >&2; exit 2; }
[ -e "$LOG" ] && { echo "refusing: $LOG exists (fresh log per launch)" >&2; exit 2; }
echo "$(date '+%F %T') r0_launch: $*" | tee "$LOG.launch"
"$@" > "$LOG" 2>&1 < /dev/null &
pid=$!
echo "$(date '+%F %T') job pid $pid (lowfree watcher: $LOWFREE)" | tee -a "$LOG.launch"
if [ "$LOWFREE" = 1 ]; then
  /bin/bash "$(dirname "$0")/lowfree_watch.sh" "$pid" 8 10 "$LOG.launch" &
fi
wait "$pid"
rc=$?
echo "$(date '+%F %T') job exit $rc" | tee -a "$LOG.launch"
tail -3 "$LOG"
exit "$rc"
