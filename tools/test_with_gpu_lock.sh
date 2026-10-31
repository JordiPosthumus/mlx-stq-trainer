#!/bin/bash
set -u
cd ~/kforge-mlxtrainer/tree; L=~/experiments/sushi/scripts/gpu-lock.sh; S=~/kforge-mlxtrainer/locks; W=tools/with_gpu_lock.sh
export GPU_LOCK_POLL_S=1
st() { /bin/bash $L status | head -1; }
echo "== 1 normal"; $W t1 -- /bin/sleep 1; st
echo "== 2 dead ours (pre-held) broken"; /bin/bash $L acquire kforge-mlxtrainer-ghost-pid999991 >/dev/null; $W t2 -- /bin/echo ran-after-break; st
echo "== 3 orphan (wrapper SIGKILLed, group alive) NOT broken; broken once the group dies while we wait"
$W t3 -- /bin/sleep 30 & P=$!; sleep 2; kill -KILL $P; sleep 1; H=$(st | cut -d" " -f1); echo holder=$H
$W t3b -- /bin/echo t3b-ran > /tmp/t3b.log 2>&1 & B=$!; sleep 4; echo "-- t3b after 4s:"; cat /tmp/t3b.log; st
kill -TERM -- -$(cat $S/$H.pgid); wait $B; echo "-- t3b after orphan died:"; cat /tmp/t3b.log; st
echo "== 4 TERM on a running job kills its whole group and releases"
$W t4 -- /bin/bash -c "sleep 41 & sleep 41" & P=$!; sleep 2; kill -TERM $P; wait $P; echo "rc=$?"; st; pgrep -f "sleep 41" || echo "group gone"
echo "== 5 TERM while WAITING abandons the ticket"
/bin/bash $L acquire someone-else >/dev/null; $W t5 -- /bin/echo SHOULD-NOT-RUN & P=$!; sleep 2; /bin/bash $L status; kill -TERM $P; wait $P; sleep 1; echo "-- after TERM:"; /bin/bash $L status
echo "== 6 foreign holder never broken; we run after it releases"
$W t6 -- /bin/echo t6-ran > /tmp/t6.log 2>&1 & P=$!; sleep 4; echo "-- t6 after 4s:"; cat /tmp/t6.log; st
/bin/bash $L release someone-else; wait $P; cat /tmp/t6.log; st
echo "== leftover sidecars:"; ls $S; pgrep -fl "with_gpu_lock|gpu-lock.sh acquire" || echo "no stray processes"
