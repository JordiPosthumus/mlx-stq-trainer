#!/bin/bash
# READ-ONLY memory log beside an MLX trainer (Jason's standing rule): every 30 s until the trainer exits. Never signals.
#   memwatch_log.sh <pid> <logfile>
set -uo pipefail
pid="${1:?pid}"; LOG="${2:?log}"
echo "time free_pct swap_used_MB compressor_MB filecache_MB anon_MB wired_MB pageins swapouts trainer_rss_MB trainer_topmem" >> "$LOG"
while kill -0 "$pid" 2>/dev/null; do
  vs="$(vm_stat)"
  pg() { echo "$vs" | awk -v k="$1" 'index($0,k)==1 {gsub("\\.","",$NF); print $NF}'; }
  mb() { echo $(( $1 * 16384 / 1048576 )); }
  free="$(memory_pressure 2>/dev/null | tail -1 | awk '{gsub("%","",$NF); print $NF}')"
  sw="$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}')"
  rss="$(ps -o rss= -p "$pid" 2>/dev/null | awk '{print int($1/1024)}')"
  tm="$(top -l 1 -pid "$pid" -stats mem 2>/dev/null | tail -1)"
  echo "$(date +%T) ${free:-?} ${sw:-?} $(mb "$(pg 'Pages occupied by compressor')") $(mb "$(pg 'File-backed pages')") $(mb "$(pg 'Anonymous pages')") $(mb "$(pg 'Pages wired down')") $(pg 'Pageins') $(pg 'Swapouts') ${rss:-?} ${tm:-?}" >> "$LOG"
  sleep 30
done
echo "$(date +%T) trainer pid $pid exited" >> "$LOG"
