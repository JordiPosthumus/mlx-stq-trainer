#!/bin/bash
# ONE M5 Max reference batch (round-0 agent rules): a separate r0_reference.py process that exits when done; starts only
# when no sushi job runs; runs under the M5 gpu-lock. Reads ONLY MANIFEST-listed entries (the builder appends a line
# after the copy finished and sha256(state) == entry.json sha256) through a view of per-file symlinks, so a half-copied
# entry is never indexed. Never deletes anything (the view only gains links). Runs the PINNED tree-r0pin r0_reference (no MemGuard; 128 GB host, under the gpu-lock).
#   m5_ref_batch.sh            build/extend the view, then run one batch
#   m5_ref_batch.sh --view-only   build/extend the view and print counts (no GPU)
set -euo pipefail
ROOT="${R0_ROOT:-/Volumes/Mover/model-work/kforge-prefix-cache/round0}"
H="${R0_HOME:-$HOME/kforge-mlxtrainer}"
VIEW="$H/ref-view"
REF="$H/r0-ref"
FROZEN="$H/r0data-frozen"
mode="${1:-run}"

new=0
total=0
for man in "$ROOT"/*/MANIFEST.sha256; do
  [ -f "$man" ] || continue
  cls="$(basename "$(dirname "$man")")"
  while IFS= read -r line; do
    case "$line" in *"  "*/state.safetensors) ;; *) echo "skip malformed manifest line in $man: $line" >&2; continue ;; esac
    rel="${line#*  }"
    ent="${rel%/state.safetensors}"
    case "$ent" in '' | */* | .*) echo "skip suspicious entry name '$ent' in $man" >&2; continue ;; esac
    src="$ROOT/$cls/$ent"
    dst="$VIEW/$cls/$ent"
    total=$((total + 1))
    if [ ! -e "$dst/state.safetensors" ]; then
      [ -f "$src/entry.json" ] && [ -f "$src/state.safetensors" ] || { echo "manifest lists missing files: $src" >&2; continue; }
      mkdir -p "$dst"
      ln -s "$src/entry.json" "$dst/entry.json"
      ln -s "$src/state.safetensors" "$dst/state.safetensors"
      new=$((new + 1))
    fi
  done < "$man"
done
refs="$(ls "$REF" 2>/dev/null | grep -c '\.npy$' || true)"
echo "$(date '+%F %T') view: $total manifest entries ($new new links); refs so far: $refs"
[ "$mode" = "--view-only" ] && exit 0

busy="$(pgrep -fl 'zig-out/bin/sushi|gen_only\.sh|m5_step\.sh|dev40_dsv41\.py' 2>/dev/null || true)"
if [ -n "$busy" ]; then
  echo "$(date '+%F %T') a sushi job is running; not starting (one GPU job per machine):"
  echo "$busy" | cut -c1-120
  exit 3
fi
cd "$H/tree-r0pin"  # the PINNED tree (dcdd272; coordinator: the judged run must not depend on unpinned code); its sidecars record trainer_git from BUILD_STAMP
MLX_METAL_GPU_ARCH=applegpu_g16s exec tools/with_gpu_lock.sh r0ref-m5 -- "$H/.venv/bin/python" tools/r0_reference.py \
  --pack "$H/pack-subset" --entries "$VIEW" --data "$FROZEN/round0.rows.jsonl" --val "$FROZEN/round0-val.rows.jsonl" \
  --ref-dir "$REF"
