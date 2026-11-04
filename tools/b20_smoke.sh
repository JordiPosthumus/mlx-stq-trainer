#!/bin/bash
# B20 GPU smoke (kforge PLAN_B20 v2 gate G2 precursor) - run on the M5 under its gpu-lock; never on CPU hosts.
#   (a) one held-out row's log-prob through layers 20..39 with B = 0 + the step-0 reference check on 3 rows,
#   (b) one `--max-steps 1 --smoke` sft_diff step on 2 training groups (t_step_s / peak_gb in <OUT>/train/log.jsonl),
#   (c) parity of ddiff_probe.logprobs_batched vs Model.logprob (max abs diff <= 1e-4).
# Paths are variables below (override by environment). Needs: a pack VIEW with all 40 layers (model-trunk-20 /
# model-layer-20 aliases), boundary-20 entries for the rows used, the B20 group file + its .meta.json, the round-0
# held-out rows file + the 40-group list, the train-bindings json, and tools/round1/ddiff_probe.py (import by path).
#   MLX_METAL_GPU_ARCH=applegpu_g16s tools/b20_smoke.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
TREE="$(cd "$HERE/.." && pwd)"
PY="${PY:-$TREE/.venv/bin/python}"
PACK="${PACK:-$HOME/experiments/mlx-stq-trainer-cache/prefix-work/view}"          # 40-layer pack view
ENTRIES="${ENTRIES:-$HOME/kforge-cache/b20}"                                        # boundary-20 entry root(s), comma-separated
DATA="${DATA:-$HOME/kforge-mlxtrainer/data/b20/b20.rows.jsonl}"                     # B20 groups (+ .meta.json beside it)
DATA_SHA="${DATA_SHA:-}"                                                            # sha256 of DATA (computed when empty)
HELDOUT="${HELDOUT:-$HOME/kforge-mlxtrainer/data/rft3-sft/round0.rows.jsonl}"      # round-0 rows (+ .meta.json)
HELDOUT_GROUPS="${HELDOUT_GROUPS:-$HOME/kforge-mlxtrainer/data/rft3-sft/round0b-offline-heldout-groups.txt}"
S_HO="${S_HO:-}"                                                                    # optional S_ho.json
BINDINGS="${BINDINGS:-$HOME/kforge-mlxtrainer/data/b20/train-bindings.json}"        # allowed (producer, binding) list
BASE_ID="${BASE_ID:-$TREE/tools/base_identity_stq175.json}"
DDIFF="${DDIFF:-$HOME/kforge/tools/round1/ddiff_probe.py}"                          # import by path (not copied)
OUT="${OUT:-$HOME/kforge-mlxtrainer/runs/b20-smoke-$(date +%Y%m%d-%H%M%S)}"
LOCK="${LOCK:-$HERE/with_gpu_lock.sh}"
GPU_ARCH="${MLX_METAL_GPU_ARCH:-applegpu_g16s}"
export MLX_METAL_GPU_ARCH="$GPU_ARCH"

for f in "$PACK/config.json" "$PACK/model-trunk-20.safetensors" "$PACK/model-layer-20.safetensors" "$DATA" "$DATA.meta.json" \
         "$HELDOUT" "$HELDOUT_GROUPS" "$BINDINGS" "$BASE_ID" "$DDIFF" "$PY"; do
  [ -e "$f" ] || { echo "missing: $f" >&2; exit 2; }
done
IFS=, read -r first_root _ <<<"$ENTRIES"
[ -d "$first_root" ] || { echo "missing entries root: $first_root" >&2; exit 2; }
[ -e "$OUT" ] && { echo "OUT exists: $OUT (fresh dir only)" >&2; exit 2; }
mkdir -p "$OUT"
if [ -z "$DATA_SHA" ]; then DATA_SHA="$(shasum -a 256 "$DATA" | awk '{print $1}')"; fi
echo "$(date '+%F %T') b20 smoke: out $OUT, data sha $DATA_SHA" | tee "$OUT/smoke.log"

# (a) + (c): one row through 20..39, the 3-row step-0 reference check, batched parity
set +e  # the pipelines below report their own status (set -e would exit before the message)
"$LOCK" b20-smoke-check -- "$PY" "$HERE/b20_smoke_check.py" --pack "$PACK" --entries "$ENTRIES" \
    --heldout-data "$HELDOUT" --heldout-groups "$HELDOUT_GROUPS" --ddiff-probe "$DDIFF" --out "$OUT/check" \
    --rows 3 --batch 2 2>&1 | tee -a "$OUT/smoke.log"
rc=${PIPESTATUS[0]}
set -e
[ "$rc" = 0 ] || { echo "smoke check (a)/(c) FAILED rc=$rc" | tee -a "$OUT/smoke.log"; exit "$rc"; }

# (b): one sft_diff step on 2 training groups (held-out reads limited to 3 groups: the step-0 reference check still
# runs on every row read), t_step_s / peak_gb in $OUT/train/log.jsonl
s_ho_arg=()
[ -n "$S_HO" ] && s_ho_arg=(--s-ho "$S_HO")
set +e
"$LOCK" b20-smoke-train -- "$PY" "$HERE/b20_r0_train.py" --pack "$PACK" --entries "$ENTRIES" --data "$DATA" \
    --arm B20-SMOKE --data-sha "$DATA_SHA" --train-bindings "$BINDINGS" --heldout-data "$HELDOUT" \
    --heldout-groups "$HELDOUT_GROUPS" ${s_ho_arg[@]+"${s_ho_arg[@]}"} --base-identity "$BASE_ID" --ddiff-probe "$DDIFF" \
    --lr 1e-4 --comp-wkv --out "$OUT/train" --smoke --max-steps 1 --smoke-groups 2 --smoke-heldout 3 --read-batch 2 \
    2>&1 | tee -a "$OUT/smoke.log"
rc=${PIPESTATUS[0]}
set -e
[ "$rc" = 0 ] || { echo "smoke train step (b) FAILED rc=$rc" | tee -a "$OUT/smoke.log"; exit "$rc"; }
echo "--- step record:" | tee -a "$OUT/smoke.log"
grep '"event": "step"' "$OUT/train/log.jsonl" | tee -a "$OUT/smoke.log"
grep '"event": "batch_check"\|"event": "read_pass"' "$OUT/train/log.jsonl" | tee -a "$OUT/smoke.log" || true  # informational
echo "$(date '+%F %T') b20 smoke OK: $OUT" | tee -a "$OUT/smoke.log"
