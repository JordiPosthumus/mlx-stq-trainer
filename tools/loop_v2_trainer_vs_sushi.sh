#!/bin/zsh
# V2: the looped trainer's logits (LoopModel.final_states + head, the cached boundary-20 entries) against sushi --loop on
# the same token ids at T = 1, 2, 3: per-position KL(trainer || sushi) and top-1. T = 1 is the trainer-vs-sushi floor
# (stock: no loop parameter is read, unless the checkpoint is a control run); T = 2 / 3 should sit near it. A gap at
# T > 1 only is the loop (entry, per-pass rings, LoRA sites or rounding); compare LORA_ROUND=sushi exports to split it.
# Each GPU run takes the lock on its own. Usage:
#   CKPT=runs/loop-sft/ckpt/step-000600 VIEW=<pack view> ENTRIES=<entries root> ITEMS=<jsonl: input_ids, loss_start>
#   tools/loop_v2_trainer_vs_sushi.sh   [LIMIT=4] [POS=128] [OUT=...] [SSD=96] [LOOPCD=0.25:first]
# LOOPCD=OMEGA[:first|prev] also compares LoopCD-Hidden at every T >= 2 (trainer T<t>cd/ against sushi --loopcd-omega):
# its gap should sit at the plain T's.
set -euo pipefail
H=${H:-${0:A:h:h}}
PY=${PY:-$HOME/kforge-mlxtrainer/.venv/bin/python}
SUSHI=${SUSHI:-$HOME/experiments/sushi-loop/zig-out/bin/sushi}
PACK=${PACK:-${SUSHI_MODELS_DIR:-$HOME/.sushi/models}/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw}
VIEW=${VIEW:-$HOME/experiments/mlx-stq-trainer-cache/prefix-work/view}
CKPT=${CKPT:?CKPT=<ckpt/step-N of a loop SFT run>}
ENTRIES=${ENTRIES:?ENTRIES=<root of the rows boundary-20 entries>}
ITEMS=${ITEMS:?ITEMS=<jsonl with input_ids and loss_start, rows the entries cover>}
OUT=${OUT:-$HOME/.sushi/runs/loop-v2-$(date +%Y%m%d-%H%M%S)}
SSD=${SSD:-96}
LIMIT=${LIMIT:-4}
POS=${POS:-128}
DEPTHS=${DEPTHS:-1,2,3}
LOCK="$H/tools/with_gpu_lock.sh"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/v2.log") 2>&1
[ -d "$OUT/export" ] || "$PY" "$H/tools/loop_export_sushi.py" "$CKPT" --out "$OUT/export"
cdargs=()
[ -n "${LOOPCD:-}" ] && cdargs=(--loop-cd "$LOOPCD")
MLX_METAL_GPU_ARCH=${MLX_METAL_GPU_ARCH:-applegpu_g16s} "$LOCK" loop-v2-trainer -- env PYTHONPATH="$H/src" "$PY" \
    "$H/tools/loop_dump_logits.py" --pack "$VIEW" --entries "$ENTRIES" --items "$ITEMS" --ckpt "$CKPT" \
    --depths "$DEPTHS" --limit "$LIMIT" --max-positions "$POS" --out "$OUT/trainer" "${cdargs[@]}"
args=()
for T in ${(s:,:)DEPTHS}; do
  "$LOCK" loop-v2-sushi-T$T -- "$SUSHI" kld capture --model "$PACK" --ds41-mlx-engine --no-mtp --ssd-budget-gb "$SSD" \
      --no-template --prompts "$OUT/trainer/prompts.jsonl" --out "$OUT/sushi-T$T" --loop "$OUT/export" --loop-depth $T
  args+=(--sushi "$T=$OUT/sushi-T$T")
  if [ -n "${LOOPCD:-}" ] && [ "$T" -ge 2 ]; then
    cdw=${LOOPCD%%:*}; cdr=prev; [ "$LOOPCD" != "$cdw" ] && cdr=${LOOPCD#*:}
    "$LOCK" loop-v2-sushi-T${T}cd -- "$SUSHI" kld capture --model "$PACK" --ds41-mlx-engine --no-mtp \
        --ssd-budget-gb "$SSD" --no-template --prompts "$OUT/trainer/prompts.jsonl" --out "$OUT/sushi-T${T}cd" \
        --loop "$OUT/export" --loop-depth $T --loopcd-omega "$cdw" --loopcd-ref "$cdr"
    args+=(--sushi "${T}cd=$OUT/sushi-T${T}cd")
  fi
done
"$PY" "$H/tools/loop_v2_compare.py" --dump "$OUT/trainer" "${args[@]}" --json "$OUT/v2.json"
