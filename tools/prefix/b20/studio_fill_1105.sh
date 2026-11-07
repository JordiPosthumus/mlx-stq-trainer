#!/bin/bash
# Studio fill plan, Jason 2026-11-05 ~14:40 ("Off-path now, Qwen at ~17:30"; off-path swapped for a base replicate
# because the off-path read is ~4.3 h, not ~2 h):
#  1) now: base dev40 greedy on the SAME engine as the early B20 tests (sushi zig-out-b20, no --lora) -> dist scoring.
#     The existing base (EVALONLY-r1-base-dev40-g-studio) ran on an older engine; this separates engine from adapter.
#  2) wait until the step-56 kernel test's generation is running (dev40_dsv41.py for main-s56), then restart the Qwen
#     chain (BASE1 is done and skipped) with QR_STOP_REQUEST moved aside; once ADAPTER1 is running, re-create the stop
#     request so the chain stops after ADAPTER1 (the step-112 Studio work goes next; BASE2/ADAPTER2 resume later).
# Never kills, never deletes. bash 3.2.
set -euo pipefail
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"; MK="$K/runs/r1-markers"
GS="$HOME/experiments/sushi-dsv41-lora-up2/scripts/dsv41-lora"
PACKS="$HOME/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
LOG="$K/runs/b20-chain/studio_fill_1105.log"
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
log "start pid $$"
cd "$K"
RUN=EVALONLY-r1-base-dev40-g-studio-b20eng
if [ "$(ls -d "runs/$RUN"/*__*/result.json 2>/dev/null | wc -l | tr -d " ")" -lt 40 ]; then  # gen_only.end is written on failure too
  # 14:39 first try: InsufficientMemory at budget 92 (86.9 GB available). The expert-cache budget changes residency /
  # speed only, not the weights or sampling, so fall back to 86.
  for bud in 92 86 82 78; do
    rc=0
    SUSHI_BIN="$HOME/experiments/sushi-dsv41-lora-up2/zig-out-b20/bin/sushi" PY=/opt/homebrew/anaconda3/bin/python3 \
      KILL_OTHER_GPU_USERS=0 DSV41_BUDGET_GB=$bud /bin/bash "$GS/gen_only.sh" "$PACKS" "$RUN" r1bbe >> "$K/runs/b20-chain/evalgen-$RUN.out" 2>&1 || rc=$?
    log "budget $bud: gen rc $rc"
    [ "$rc" = 0 ] && break
    grep -q InsufficientMemory "$K/runs/b20-chain/evalgen-$RUN.out" || break
    sleep 30
  done
  touch "runs/$RUN/EVAL-MEASUREMENT-ONLY" 2>/dev/null || true
  log "base b20-engine gen rc $rc"
  if [ "$rc" = 0 ]; then python3 -m dist.producers add-run "$RUN" "runs/$RUN" --priority 85 --final >> "$LOG" 2>&1 || log "add-run rc $?"; fi
fi
# 2) Qwen after the step-56 generation has the Studio
while ! pgrep -f "dev40_dsv41.py --out .*EVALONLY-r1-B20-main-s56" > /dev/null; do
  [ -e "$MK/B20_STOP" ] && { log "B20_STOP; not restarting Qwen"; exit 0; }
  [ -e "$MK/B20_EARLY_MAIN_S56_QUEUED" ] && break
  sleep 120
done
log "step-56 generation running; restarting the Qwen chain"
[ -e "$MK/QR_STOP_REQUEST" ] && mv "$MK/QR_STOP_REQUEST" "$MK/QR_STOP_REQUEST.done-1155"
[ -e "$MK/QR_STOP" ] && mv "$MK/QR_STOP" "$MK/QR_STOP.1155-requested"
nohup /bin/bash "$K/tools/qwen_rep/qwen_rep.sh" >> "$K/runs/qwen-rep/chain.out" 2>&1 < /dev/null &
log "qwen_rep.sh pid $!"
while [ ! -e "$MK/QR_ADAPTER1_RUNNING" ]; do
  [ -e "$MK/QR_STOP" ] && { log "Qwen chain stopped before ADAPTER1 ($(cat "$MK/QR_STOP"))"; exit 0; }
  sleep 60
done
echo "$(date '+%F %T') stop after ADAPTER1 so the step-112 Studio work goes next (studio_fill_1105.sh)" > "$MK/QR_STOP_REQUEST"
log "ADAPTER1 running; QR_STOP_REQUEST re-created (chain stops after ADAPTER1)"
