#!/bin/bash
# 2026-11-05 15:55: restart the Qwen chain (ADAPTER1 only) once the step-56 kernel generation has FINISHED
# (B20_EARLY_MAIN_S56_QUEUED written by b20_early_dev40_v2.sh after gen). No-op if a Qwen chain is already running.
set -euo pipefail
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"
LOG="$K/runs/b20-chain/studio_fill_1105.log"; log() { echo "$(date '+%F %T') [qwen_after_s56] $*" >> "$LOG"; }
log "start pid $$"
while [ ! -e "$MK/B20_EARLY_MAIN_S56_QUEUED" ]; do [ -e "$MK/B20_STOP" ] && { log "B20_STOP"; exit 0; }; sleep 120; done
log "s56 gen finished: $(cat "$MK/B20_EARLY_MAIN_S56_QUEUED")"
if pgrep -f "tools/qwen_rep/qwen_rep.sh" > /dev/null; then log "Qwen chain already running; nothing to do"; exit 0; fi
[ -e "$MK/QR_ADAPTER1_DONE" ] && { log "ADAPTER1 already done; not restarting"; exit 0; }
[ -e "$MK/QR_STOP_REQUEST" ] && mv "$MK/QR_STOP_REQUEST" "$MK/QR_STOP_REQUEST.done-$(date +%H%M)"
[ -e "$MK/QR_STOP" ] && mv "$MK/QR_STOP" "$MK/QR_STOP.$(date +%H%M)"
nohup /bin/bash "$K/tools/qwen_rep/qwen_rep.sh" >> "$K/runs/qwen-rep/chain.out" 2>&1 < /dev/null &
log "qwen_rep.sh pid $!"
while [ ! -e "$MK/QR_ADAPTER1_RUNNING" ] || [ "$(find "$MK/QR_ADAPTER1_RUNNING" -newer "$MK/B20_EARLY_MAIN_S56_QUEUED" | wc -l | tr -d ' ')" = 0 ]; do
  [ -e "$MK/QR_STOP" ] && { log "Qwen stopped before ADAPTER1"; exit 0; }; sleep 60; done
echo "$(date '+%F %T') stop after ADAPTER1 so the step-112 Studio work goes next (qwen_after_s56.sh)" > "$MK/QR_STOP_REQUEST"
log "ADAPTER1 running; QR_STOP_REQUEST re-created"
