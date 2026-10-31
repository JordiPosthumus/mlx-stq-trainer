#!/bin/bash
# Sync the trainer tree to a Mac (no .git there) and stamp it, so every result file can name the code it ran.
#   tools/sync_to_host.sh user@host [remote_dir=kforge-mlxtrainer/tree]
set -euo pipefail
cd "$(dirname "$0")/.."
host="$1"; dest="${2:-kforge-mlxtrainer/tree}"
sha="$(git rev-parse --short HEAD)"
dirty="$(git status --porcelain --untracked-files=no | wc -l | tr -d ' ')"
printf '{"git": "%s", "dirty_files": %s, "synced_at": "%s", "from": "%s"}\n' "$sha" "$dirty" "$(date '+%F %T %Z')" "$(hostname)" > BUILD_STAMP.json
rsync -a --delete --exclude .git --exclude .venv --exclude runs --exclude 'bench/out' ./ "$host:$dest/"
echo "synced $sha (dirty files: $dirty) -> $host:$dest"
