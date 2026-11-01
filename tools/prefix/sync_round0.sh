#!/bin/bash
# Round-0 relay: every producer host's out dirs -> Vejas:~/kforge-prefix-cache/round0/<producer-class-slug>/ (one
# binding per class dir, sha-verified by sync_entries.sh), then regenerate round0/train_bindings.json (the trainer's
# --train-bindings recorded list) from every class dir's binding.json. Never deletes anything.
# (jason-m2-MacBook skipped by the coordinator 2026-10-31: no 116 GB pack on the 95%-full laptop.)
#   sync_round0.sh            (run on the Studio)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
DST=Vejas-MacBook.local
ROOT='~/kforge-prefix-cache/round0'
rc=0
# <src-host> <src-dir> <class-slug>
while read -r host dir slug; do
  [ -n "$host" ] || continue
  if ! { if [ "$host" = local ]; then eval "test -f $dir/binding.json"; else ssh -n -o ConnectTimeout=8 "$host" "test -f $dir/binding.json"; fi; }; then
    echo "skip $host:$dir (no binding.json yet or host unreachable)"; continue
  fi
  "$here/sync_entries.sh" "$host" "$dir" "$DST" "$ROOT/$slug" < /dev/null || rc=1
done <<'EOF'
opentestimony-mini.local ~/kforge-prefix/round0/out_val apple-m4-pro
opentestimony-mini.local ~/kforge-prefix/round0/out_train apple-m4-pro
Vejas-MacBook.local ~/kforge-prefix/round0/out_train apple-m5-pro
local ~/experiments/mlx-stq-trainer-cache/prefix-work/round0/out_train apple-m1-ultra
EOF
ssh "$DST" "~/kforge-prefix/venv/bin/python - $ROOT" <<'PY'
import hashlib, json, os, sys
from pathlib import Path
sys.path.insert(0, os.path.expanduser("~/kforge-prefix/x/merged"))
from exl3_mlx.prefix.writer import canonical
root = Path(os.path.expanduser(sys.argv[1])); root.mkdir(parents=True, exist_ok=True)
out = []
for b in sorted(root.glob("*/binding.json")):
    binding = json.loads(b.read_text())["binding"]
    n = len(list(b.parent.glob("*/entry.json")))
    out.append({"producer": binding["producer"], "binding_sha256": hashlib.sha256(canonical(binding)).hexdigest(),
                "class_dir": b.parent.name, "device": binding.get("device"), "entries": n})
tmp = root / ".train_bindings.json.tmp"
tmp.write_text(json.dumps(out, indent=1) + "\n")
tmp.rename(root / "train_bindings.json")
print("train_bindings.json:", [(o["class_dir"], o["binding_sha256"][:12], o["entries"]) for o in out])
PY
exit "$rc"
