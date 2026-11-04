#!/bin/bash
# detach.sh <log> <cmd...>: run fully detached (new session via perl POSIX::setsid, nohup, stdin /dev/null).
set -euo pipefail
LOG="$1"; shift
nohup perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV' "$@" > "$LOG" 2>&1 < /dev/null &
echo "detached pid $!"
