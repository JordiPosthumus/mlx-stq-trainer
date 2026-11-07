#!/bin/bash
# 2026-11-05 17:20 (Jason: keep the Studio on DeepSeek): dev40 k3 (--samples 3 --temperature 0.6, the base k3 args)
# for a B20 adapter on the B20 sushi build, after the Studio GPU is free -> dist scoring (bumped to 1500 by
# dist/state/b20_priority_bump.py). Usage: b20_k3_gen.sh <tag> <adapter dir> <prefix>. Never kills. bash 3.2.
set -euo pipefail
TAG="${1:?tag}"; AD="${2:?adapter dir}"; PRE="${3:?prefix}"
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"; CL="$K/runs/b20-chain"
GS="$HOME/experiments/sushi-dsv41-lora-up2/scripts/dsv41-lora"
PACKS="$HOME/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
RUN="EVALONLY-r1-B20-$TAG-dev40-k3-studio"; LOG="$CL/k3-$TAG.log"
UT="$(printf '%s' "$TAG" | tr 'a-z-' 'A-Z_')"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
log "start pid $$ run $RUN"
cd "$K"
LORA=(); [ "$AD" = none ] || LORA=(--lora "$AD")
# free = the Studio gpu-lock reports "free" AND no sushi server runs (process-name patterns alone match the
# long-lived layergate watcher and the ssh that drives the M5 trainer)
busy() { [ "$(/bin/bash "$HOME/experiments/sushi/scripts/gpu-lock.sh" status 2>/dev/null | head -1)" != free ] || pgrep -f "zig-out[^ ]*/bin/sushi |sushi_eval\.sh" > /dev/null; }
while busy; do
  [ -e "$MK/B20_STOP" ] && { log "B20_STOP"; exit 0; }; sleep 60; done
log "Studio GPU free; generating"
for bud in 92 86 82 78; do
  rc=0
  SUSHI_BIN="$HOME/experiments/sushi-dsv41-lora-up2/zig-out-b20/bin/sushi" PY=/opt/homebrew/anaconda3/bin/python3 \
    KILL_OTHER_GPU_USERS=0 DSV41_BUDGET_GB=$bud /bin/bash "$GS/gen_only.sh" "$PACKS" "$RUN" "$PRE" ${LORA[@]+"${LORA[@]}"} \
    --samples 3 --temperature 0.6 >> "$CL/evalgen-$RUN.out" 2>&1 || rc=$?
  log "budget $bud: gen rc $rc"
  [ "$rc" = 0 ] && break
  tail -40 "$CL/evalgen-$RUN.out" | grep -q InsufficientMemory || break
  sleep 30
done
touch "runs/$RUN/EVAL-MEASUREMENT-ONLY" 2>/dev/null || true
if [ "$rc" = 0 ]; then python3 -m dist.producers add-run "$RUN" "runs/$RUN" --priority 90 --final >> "$LOG" 2>&1 || log "add-run rc $?"; fi
echo "$(date '+%F %T') k3 $TAG gen rc $rc (scoring queued if 0)" > "$MK/B20_K3_${UT}_QUEUED"
