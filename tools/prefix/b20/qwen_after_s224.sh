#!/bin/bash
# 2026-11-06 (Jason: "when there is time, do the reevaluation of the qwen work"): restart the Qwen replication chain
# (remaining arms: ADAPTER1 resumes from its kept results, then BASE2, ADAPTER2) once the step-224 DeepSeek dev40
# greedy generation has finished (B20_EARLY_MAIN_S224_QUEUED), or at once on B20_STOP. No stop request after ADAPTER1
# this time. No-op if a Qwen chain is already running. Never kills, never deletes. bash 3.2.
set -euo pipefail
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"
LOG="$K/runs/b20-chain/studio_fill_1105.log"; log() { echo "$(date '+%F %T') [qwen_after_s224] $*" >> "$LOG"; }
log "start pid $$"
while [ ! -e "$MK/B20_EARLY_MAIN_S224_QUEUED" ] && [ ! -e "$MK/B20_STOP" ]; do sleep 120; done
log "trigger: $(cat "$MK/B20_EARLY_MAIN_S224_QUEUED" 2>/dev/null || cat "$MK/B20_STOP")"
if pgrep -f "tools/qwen_rep/qwen_rep.sh" > /dev/null; then log "Qwen chain already running; nothing to do"; exit 0; fi
[ -e "$MK/QR_DONE" ] && { log "QR_DONE exists; nothing to do"; exit 0; }
[ -e "$MK/QR_STOP_REQUEST" ] && mv "$MK/QR_STOP_REQUEST" "$MK/QR_STOP_REQUEST.done-$(date +%m%d%H%M)"
[ -e "$MK/QR_STOP" ] && mv "$MK/QR_STOP" "$MK/QR_STOP.$(date +%m%d%H%M)"
[ -e "$MK/QR_ADAPTER1_RUNNING" ] && mv "$MK/QR_ADAPTER1_RUNNING" "$MK/QR_ADAPTER1_RUNNING.stale-$(date +%m%d%H%M)"
nohup /bin/bash "$K/tools/qwen_rep/qwen_rep.sh" >> "$K/runs/qwen-rep/chain.out" 2>&1 < /dev/null &
log "qwen_rep.sh pid $! (all remaining arms)"
