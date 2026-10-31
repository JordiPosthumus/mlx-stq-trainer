#!/bin/bash
# Run the trainer's GPU tests on this host under the shared gpu-lock (LEARNINGS P12). Usage: tools/gpu_test.sh [pytest args]
set -euo pipefail
cd "$(dirname "$0")/.."
L="$HOME/experiments/sushi/scripts/gpu-lock.sh"
OWNER="mlx-stq-trainer-tests-$$"
PY="${PY:-.venv/bin/python}"
held=0
trap 'if [ "$held" = 1 ]; then /bin/bash "$L" release "$OWNER" || true; fi' EXIT
/bin/bash "$L" acquire "$OWNER" >/dev/null
held=1
echo "lock acquired $(date '+%F %T'); load1 $(sysctl -n vm.loadavg | awk '{print $2}')"
rc=0
PYTHONPATH=src "$PY" -m pytest -q -m gpu "$@" || rc=$?
echo "pytest rc=$rc $(date '+%F %T'); load1 $(sysctl -n vm.loadavg | awk '{print $2}')"
exit "$rc"
