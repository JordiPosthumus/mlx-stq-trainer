#!/bin/bash
# approved move semantics for the mini's training entries: one mini_move batch every 15 min (offset from the sync loop)
set -euo pipefail
while :; do
  echo "=== $(date '+%F %T')"
  python3 ~/experiments/mlx-stq-trainer/tools/prefix/mini_move.py 2>&1 || echo "mini_move rc nonzero (batch aborted; nothing deleted in an aborted batch)"
  sleep 900
done
