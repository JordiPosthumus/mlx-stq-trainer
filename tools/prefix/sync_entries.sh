#!/bin/bash
# Relay finished prefix entries from a producer host to the training host and verify them there (run on a host that
# can ssh to both, e.g. the Studio). Never deletes anything on either side.
#   sync_entries.sh <src-host> <src-out-dir> <dst-host> <dst-dir>
# - An entry is complete when <entry>/entry.json exists (the writer renames it into place last).
# - binding.json must be byte-identical on both sides (one binding per run); it is copied when dst has none.
# - After the copy, dst recomputes sha256(state.safetensors) and compares it with entry.json "sha256"; verified
#   entries are appended to <dst-dir>/MANIFEST.sha256 ("<sha256>  <entry>/state.safetensors"). Entries already in
#   the manifest are skipped. A mismatch aborts (rc 1) and leaves that entry out of the manifest.
set -euo pipefail
src_host="${1:?src host}"; src_dir="${2:?src dir}"; dst_host="${3:?dst host}"; dst_dir="${4:?dst dir}"
log() { echo "$(date '+%F %T') [sync_entries] $*"; }
# src host "local" = this machine (the Studio cannot ssh to itself)
on_src() { if [ "$src_host" = local ]; then /bin/bash -c "$1"; else ssh "$src_host" "$1"; fi; }

ssh "$dst_host" "mkdir -p $dst_dir && touch $dst_dir/MANIFEST.sha256"
src_bind="$(on_src "shasum -a 256 $src_dir/binding.json | cut -d' ' -f1")"
dst_bind="$(ssh "$dst_host" "if [ -f $dst_dir/binding.json ]; then shasum -a 256 $dst_dir/binding.json | cut -d' ' -f1; fi")"
if [ -z "$dst_bind" ]; then
  on_src "cat $src_dir/binding.json" | ssh "$dst_host" "cat > $dst_dir/binding.json"
  log "binding.json copied ($src_bind)"
elif [ "$dst_bind" != "$src_bind" ]; then
  log "binding mismatch: src $src_bind dst $dst_bind; refusing to mix"; exit 1
fi

done_list="$(ssh "$dst_host" "awk '{print \$2}' $dst_dir/MANIFEST.sha256 | cut -d/ -f1")"
todo=""
n=0
while IFS= read -r e; do
  [ -n "$e" ] || continue
  if printf '%s\n' "$done_list" | grep -qx "$e"; then continue; fi
  todo="$todo $e"; n=$((n + 1))
done < <(on_src "cd $src_dir && for d in */; do d=\${d%/}; [ -f \"\$d/entry.json\" ] && [ -f \"\$d/state.safetensors\" ] && echo \"\$d\"; done; true")
log "$n new complete entries on $src_host:$src_dir"
[ "$n" -gt 0 ] || exit 0

# shellcheck disable=SC2086
on_src "cd $src_dir && tar -cf - $todo" | ssh "$dst_host" "cd $dst_dir && tar -xf -"
bad=0
for e in $todo; do
  res="$(ssh "$dst_host" "cd $dst_dir && python3 -c 'import json,hashlib,sys
e=sys.argv[1]; want=json.load(open(e+\"/entry.json\"))[\"sha256\"]
h=hashlib.sha256()
with open(e+\"/state.safetensors\",\"rb\") as f:
    for b in iter(lambda: f.read(1<<24), b\"\"): h.update(b)
got=h.hexdigest(); print(\"OK\" if got==want else \"BAD\", got)' $e")"
  case "$res" in
    "OK "*) ssh "$dst_host" "echo '${res#OK }  $e/state.safetensors' >> $dst_dir/MANIFEST.sha256" ;;
    *) log "VERIFY FAILED $e: $res"; bad=1 ;;
  esac
done
log "verified $(echo $todo | wc -w | tr -d ' ') entries; manifest now $(ssh "$dst_host" "wc -l < $dst_dir/MANIFEST.sha256" | tr -d ' ') lines"
exit "$bad"
