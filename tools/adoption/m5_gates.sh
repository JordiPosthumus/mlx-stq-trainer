#!/bin/bash
# The three adapter gates for a round-0 export (args: <export dir> <adapter sha256> <tag>) on the M5 Max, as for the r0-smoke
# (upgrade_m5_r0_gates.sh + upgrade_m5_r0_faithful.sh), with fixtures reused READ-ONLY from upgrade-4d947bf-m5:
#   1. trainer-side faithful fixture: pinned tools/gate_fixture.py on the gate-parity entries (under with_gpu_lock)
#   2. zero gate:  gate_zero.sh   (stock fixture = the s81 zero gate's fx-stock, same binary/prompts)
#   3. wide gate:  gate_wide.sh   (WANT_BOUND 32, default adapter rft1-s81, v140 bin = this binary as in the smoke)
#   4. faithful:   sushi kld compare --lora <export> on stq-trainer-parity + gate_retention.py vs s81-base + trainer.json
# New output dir; nothing outside it is written. Run inside a held foreground ssh with HUP ignored.
set -uo pipefail
export PY=/opt/homebrew/anaconda3/bin/python3
UP="$HOME/experiments/sushi-dsv41-lora-up"; SD="$UP/scripts/dsv41-lora"
. "$SD/lib.sh"
PACK="$HOME/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
K="$HOME/Documents/Codex/2026-10-12/can-we-create-a-new-experiments/kforge"
EXP="${1:?export dir}"; WANT_SHA="${2:?adapter sha256}"; TAG="${3:?tag}"
UPG="$OUT_ROOT/upgrade-4d947bf-m5"
OUT="$OUT_ROOT/$TAG-gates"; mkdir -p "$OUT"; LOG="$OUT/gates.log"
note() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
[ "$(shasum -a 256 "$EXP/adapter.safetensors" | awk '{print $1}')" = "$WANT_SHA" ] || { note "export sha mismatch"; exit 2; }
note "binary $SUSHI_BIN $(shasum -a 256 "$SUSHI_BIN" | cut -c1-16); export $WANT_SHA"
# 1. trainer fixture (MLX, pinned tree)
if [ ! -s "$OUT/gate-fixture/trainer.json" ]; then
  ( cd "$HOME/kforge-mlxtrainer/tree-r0pin" && MLX_METAL_GPU_ARCH=applegpu_g16s tools/with_gpu_lock.sh $TAG-gatefx -- \
      "$HOME/kforge-mlxtrainer/.venv/bin/python" tools/gate_fixture.py --pack "$HOME/kforge-mlxtrainer/pack-subset" \
      --entries "$HOME/kforge-prefix-cache/gate-parity" --producer dsv41-cpu --fixture "$HOME/.sushi/runs/stq-trainer-parity" \
      --adapter "$EXP" --out "$OUT/gate-fixture" ) > "$OUT/gate-fixture.out" 2>&1
  note "trainer fixture rc=$? $(tail -1 "$OUT/gate-fixture.out" | cut -c1-160)"
fi
# 2. zero gate
mkdir -p "$OUT/zero-$TAG"
[ -d "$OUT/zero-$TAG/fx-stock" ] || cp -R "$UPG/zero-s81/fx-stock" "$OUT/zero-$TAG/fx-stock"
env OUT_ROOT="$OUT" /bin/bash "$SD/gate_zero.sh" "$PACK" "$EXP" $TAG > "$OUT/gate-zero.out" 2>&1
note "zero gate rc=$? $(tail -1 "$OUT/gate-zero.out" | cut -c1-160)"
# 3. wide gate
env OUT_ROOT="$OUT" FX="$UPG/zero-s81/fx-stock" SUSHI_V140_BIN="$SUSHI_BIN" WANT_BOUND=32 /bin/bash "$SD/gate_wide.sh" \
  "$PACK" "$EXP" "$EXP" "$K/adapters/rft1-s81" $TAG > "$OUT/gate-wide.out" 2>&1
note "wide gate rc=$? $(tail -1 "$OUT/gate-wide.out" | cut -c1-160)"
# 4. faithful
if [ ! -s "$OUT/faithful-$TAG.json" ]; then
  lock_acquire "$TAG-faithful-$$"
  "$SUSHI_BIN" kld compare --model "$PACK" --fixture "$HOME/.sushi/runs/stq-trainer-parity" --no-template --ssd-budget-gb "$BUDGET" \
    --json "$OUT/faithful-$TAG.json" --lora "$EXP" > "$OUT/faithful-$TAG.log" 2>&1
  note "sushi kld compare --lora rc=$?"
  lock_release
fi
"$PY" "$UP/upgrade-gate-inputs/gate_retention.py" "$UPG/s81-base.json" "$OUT/faithful-$TAG.json" "$OUT/gate-fixture/trainer.json" > "$OUT/faithful-verdict.txt" 2>&1
note "faithful verdict: $(grep -E 'VERDICT|POOLED' "$OUT/faithful-verdict.txt" | tr '\n' ' ' | cut -c1-300)"
note "GATES DONE"
