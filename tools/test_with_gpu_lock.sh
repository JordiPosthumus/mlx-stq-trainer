#!/bin/bash
# Scenario test for tools/with_gpu_lock.sh (fleet grammar). Uses a PRIVATE lock dir so it never touches the host lock.
set -u
cd "$(dirname "$0")/.."
export GPU_LOCK_DIR="$(mktemp -d)/lock.d" GPU_LOCK_POLL_S=1
L=~/experiments/sushi/scripts/gpu-lock.sh; W=tools/with_gpu_lock.sh
st() { /bin/bash $L status | head -1; }
fail=0; check() { if eval "$2"; then echo "PASS $1"; else echo "FAIL $1"; fail=1; fi; }
$W t1 -- /bin/sleep 1 2>/dev/null; check "1 normal run releases" '[ "$(st)" = free ]'
/bin/bash $L acquire "train:mlxtrainer-ghost:0:999991" >/dev/null
$W t2 -- /bin/echo ran > /tmp/wgl2.log 2>&1; check "2 dead holder of ours is broken" 'grep -q ran /tmp/wgl2.log && [ "$(st)" = free ]'
$W t3 -- /bin/sleep 30 2>/dev/null & P=$!; sleep 2; H=$(st | cut -d" " -f1); kill -KILL $P; sleep 1
$W t3b -- /bin/echo t3b-ran > /tmp/wgl3.log 2>&1 & B=$!; sleep 4
check "3a orphaned job keeps its lock (wrapper SIGKILLed, group alive)" '! grep -q t3b-ran /tmp/wgl3.log && [ "$(st | cut -d" " -f1)" = "$H" ]'
pkill -KILL -g "${H##*:}"; wait $B
check "3b broken once the orphaned group is gone; waiter runs" 'grep -q t3b-ran /tmp/wgl3.log && [ "$(st)" = free ]'
$W t4 -- /bin/bash -c "sleep 41 & sleep 41" 2>/dev/null & P=$!; sleep 2; kill -TERM $P; wait $P
check "4 TERM kills the whole job group and releases" '[ "$(st)" = free ] && ! pgrep -f "sleep 41" >/dev/null'
/bin/bash $L acquire someone-else >/dev/null
$W t5 -- /bin/echo SHOULD-NOT-RUN > /tmp/wgl5.log 2>&1 & P=$!; sleep 2; kill -TERM $P; wait $P; sleep 1
check "5 TERM while waiting abandons the ticket" '! grep -q SHOULD-NOT-RUN /tmp/wgl5.log && [ -z "$(/bin/bash $L status | sed -n 2p)" ]'
$W t6 -- /bin/echo t6-ran > /tmp/wgl6.log 2>&1 & P=$!; sleep 3
check "6a a foreign holder is never broken" '! grep -q t6-ran /tmp/wgl6.log && [ "$(st | cut -d" " -f1)" = someone-else ]'
/bin/bash $L release someone-else; wait $P
check "6b runs after the foreign holder releases" 'grep -q t6-ran /tmp/wgl6.log && [ "$(st)" = free ]'
/bin/bash $L acquire "train:otherjob:0:999992" >/dev/null
$W t7 -- /bin/echo t7-ran > /tmp/wgl7.log 2>&1 & P=$!; sleep 3
check "7 a dead fleet holder that is not ours is left to its own breaker" '! grep -q t7-ran /tmp/wgl7.log'
/bin/bash $L break "train:otherjob:0:999992" 2>/dev/null; wait $P
check "8 no stray processes" '! pgrep -f "with_gpu_lock.sh t[0-9]" >/dev/null'
exit $fail
