#!/bin/bash
# M5 side of the stream smoke (REVIEW2 code F5): release the withheld entry only after the smoke trainer has logged a
# wait event (or give up after 60 min). Args: <smoke run dir> <Mover out_studio> <smoke root> <entry name>
set -euo pipefail
SD="$1"; SRCD="$2"; SM="$3"; WH="$4"
for _ in $(seq 1 240); do
  if [ -f "$SD/log.jsonl" ] && grep -q '"event": "wait"' "$SD/log.jsonl"; then
    cp -R "$SRCD/$WH" "$SM/.tmp_$WH" && mv "$SM/.tmp_$WH" "$SM/$WH"
    echo "$(date '+%F %T') released $WH after the wait event" >> "$SD.release.log"; exit 0
  fi
  sleep 15
done
echo "$(date '+%F %T') no wait event within 60 min; not released" >> "$SD.release.log"
