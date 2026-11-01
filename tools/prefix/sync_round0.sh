#!/bin/bash
# Round-0 relay: every producer host's out dirs -> each TARGET's <root>/<producer-class-slug>/ (one binding per class
# dir, sha recomputed ON the target by sync_entries.sh), then regenerate <root>/train_bindings.json (the trainer's
# --train-bindings recorded list) from every class dir's binding.json (canonical hashing done here on the Studio, so
# targets need no venv). Never deletes anything. A target below its free-space floor is skipped and reported.
# (jason-m2-MacBook skipped by the coordinator 2026-10-31: no 116 GB pack on the 95%-full laptop.)
#   sync_round0.sh            (run on the Studio)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
rc=0
# <target-host> <root> <min-free-GB>   (a target is active only if listed here)
TARGETS='Vejas-MacBook.local ~/kforge-prefix-cache/round0 40'
if [ -f "$here/sync_targets.extra" ]; then TARGETS="$TARGETS
$(grep -v '^#' "$here/sync_targets.extra")"; fi
while read -r DST ROOT FLOOR; do
  [ -n "$DST" ] || continue
  free=$(ssh -n -o ConnectTimeout=8 "$DST" "mkdir -p $ROOT && df -g $ROOT/ | tail -1 | awk '{print \$4}'" 2>/dev/null || echo "")
  case "$free" in '' | *[!0-9]*) echo "TARGET $DST unreachable or bad df ('$free'); skipped"; rc=1; continue ;; esac
  if [ "$free" -lt "$((FLOOR + 5))" ]; then echo "TARGET $DST: ${free} GB free < floor ${FLOOR}+5; SKIPPED"; rc=1; continue; fi
  echo "--- target $DST:$ROOT (${free} GB free)"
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
  python3 - "$DST" "$ROOT" "$here/../../src" <<'PY' || rc=1
import hashlib, json, subprocess, sys
dst, root, src = sys.argv[1:4]
sys.path.insert(0, src)
from exl3_mlx.prefix.writer import canonical
def ssh(cmd, inp=None):
    return subprocess.run(["ssh", "-o", "ConnectTimeout=10", dst, cmd], input=inp, capture_output=True, text=True,
                          check=True).stdout
dirs = [d for d in ssh(f"cd {root} && for d in $(ls -1); do [ -f $d/binding.json ] && echo $d; done; true").split()]
out = []
for d in sorted(dirs):
    binding = json.loads(ssh(f"cat {root}/{d}/binding.json"))["binding"]
    n = int(ssh(f"cd {root}/{d} && ls -1 | grep -c '^[0-9a-f]\\{{64\\}}$' || true").strip() or 0)
    out.append({"producer": binding["producer"], "binding_sha256": hashlib.sha256(canonical(binding)).hexdigest(),
                "class_dir": d, "device": binding.get("device"), "entries": n})
ssh(f"cat > {root}/.train_bindings.json.tmp && mv {root}/.train_bindings.json.tmp {root}/train_bindings.json",
    json.dumps(out, indent=1) + "\n")
print(f"{dst} train_bindings.json:", [(o["class_dir"], o["binding_sha256"][:12], o["entries"]) for o in out])
PY
done <<< "$TARGETS"
exit "$rc"
