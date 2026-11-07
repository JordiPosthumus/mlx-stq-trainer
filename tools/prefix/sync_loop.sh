#!/bin/bash
set -euo pipefail
while :; do
  echo "=== $(date '+%F %T')"
  ~/experiments/mlx-stq-trainer/tools/prefix/sync_round0.sh 2>&1 | grep -v "no matches found" || echo "sync rc nonzero"
  sleep 900
done
