#!/bin/bash
# Prints IDLE when the M5 gpu-lock is free and no sushi/gen/dev40/queue-step process runs; else BUSY <why>.
set -euo pipefail
st="$(/bin/bash "$HOME/experiments/sushi/scripts/gpu-lock.sh" status 2>&1 | head -1 || true)"
p="$(pgrep -fl 'zig-out/bin/sushi|gen_only\.sh|m5_step\.sh|dev40_dsv41\.py|score_m5' 2>/dev/null | grep -v m5_idle || true)"
if [ "$st" = "free" ] && [ -z "$p" ]; then echo IDLE; else echo "BUSY lock=[$st] procs=[$(echo "$p" | cut -c1-80 | tr '\n' ';')]"; fi
