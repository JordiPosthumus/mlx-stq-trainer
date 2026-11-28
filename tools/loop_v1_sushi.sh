#!/bin/zsh
# V1: sushi --loop on the real pack against sushi's own stock forward (both on the MLX engine, the loop's only side).
#   1. the real export at --loop-depth 1 == stock: KLD 0 and the same greedy tokens (nothing of the loop is read)
#   2. the identity export (--zero: every gate and LoRA B at 0) at T = 2 and 3 == stock: KLD 0 (per-pass rings, anchor,
#      re-selection and the entry's anchor short-cut on the real pack)
#   3. prefix-cache restore == cold prefill at T = 2 (real export): the same greedy text from a cold server and from a
#      second request that restores the first's state
# Each GPU run takes the lock on its own. Usage:
#   CKPT=runs/loop-sft/ckpt/step-000600 tools/loop_v1_sushi.sh   [LONG=<jsonl of 32K prompts>] [OUT=...] [SSD=96]
set -euo pipefail
H=${H:-${0:A:h:h}}
PY=${PY:-$HOME/kforge-mlxtrainer/.venv/bin/python}
SUSHI=${SUSHI:-$HOME/experiments/sushi-loop/zig-out/bin/sushi}
PACK=${PACK:-${SUSHI_MODELS_DIR:-$HOME/.sushi/models}/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw}
CKPT=${CKPT:?CKPT=<ckpt/step-N of a loop SFT run>}
OUT=${OUT:-$HOME/.sushi/runs/loop-v1-$(date +%Y%m%d-%H%M%S)}
SSD=${SSD:-96}
PORT=${PORT:-12399}
LOCK="$H/tools/with_gpu_lock.sh"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/v1.log") 2>&1
echo "[v1] sushi $(git -C ${SUSHI:h:h:h} rev-parse --short HEAD 2>/dev/null) $(stat -f %Sm "$SUSHI"), pack $PACK, ckpt $CKPT"
[ -d "$OUT/export" ] || "$PY" "$H/tools/loop_export_sushi.py" "$CKPT" --out "$OUT/export"
[ -d "$OUT/zero" ] || "$PY" "$H/tools/loop_export_sushi.py" "$CKPT" --out "$OUT/zero" --zero
common=(--model "$PACK" --ds41-mlx-engine --no-mtp --ssd-budget-gb "$SSD")
sets=(short:standard4)
[ -n "${LONG:-}" ] && sets+=(long:$LONG)
for s in $sets; do
  name=${s%%:*}; src=${s#*:}
  # each result is kept: a re-run (OUT=<same dir>) redoes only what is missing
  [ -f "$OUT/stock-$name/baseline.json" ] || \
    "$LOCK" loop-v1-stock-$name -- "$SUSHI" kld capture "${common[@]}" --prompts "$src" --out "$OUT/stock-$name" --tokens 64
  [ -f "$OUT/T1-$name.json" ] || "$LOCK" loop-v1-T1-$name -- "$SUSHI" kld compare "${common[@]}" \
      --fixture "$OUT/stock-$name" --loop "$OUT/export" --loop-depth 1 --json "$OUT/T1-$name.json"
  for T in 2 3; do
    [ -f "$OUT/zeroT$T-$name.json" ] || "$LOCK" loop-v1-zeroT$T-$name -- "$SUSHI" kld compare "${common[@]}" \
        --fixture "$OUT/stock-$name" --loop "$OUT/zero" --loop-depth $T --json "$OUT/zeroT$T-$name.json"
  done
done
# 3. prefix-cache restore at T = 2: request A (a prompt), then B (A + one more user turn) twice on one server (the
#    second B restores the first's state), then B alone on a cold server. Greedy, so the texts must be the same bytes.
body() { "$PY" - "$1" <<'PYEOF'
import json, sys
turns = ["Write a Python function that merges two sorted lists, then explain its complexity.",
         "Now make it work for k sorted lists with a heap."]
msgs = [{"role": "user", "content": turns[0]}]
if sys.argv[1] == "B":
    msgs += [{"role": "assistant", "content": "def merge(a, b): ..."}, {"role": "user", "content": turns[1]}]
print(json.dumps({"model": "x", "messages": msgs, "temperature": 0, "max_tokens": 96, "stream": False}))
PYEOF
}
serve_run() {  # $1 = tag, rest = request names in order
  local tag=$1; shift
  "$SUSHI" --serve "${common[@]}" --loop "$OUT/export" --loop-depth 2 --port $PORT --log-file "$OUT/serve-$tag.log" &
  local pid=$!
  for i in {1..600}; do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
    kill -0 $pid 2>/dev/null || { echo "[v1] server $tag exited before /health (see serve-$tag.log)"; return 1; }
    sleep 1
  done
  local k=0
  for r in "$@"; do
    k=$((k + 1))
    body $r | curl -sf "http://127.0.0.1:$PORT/v1/chat/completions" -H 'content-type: application/json' -d @- \
      | "$PY" -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]; t=(m.get("reasoning_content") or "")+"\n----\n"+(m.get("content") or ""); assert t.strip("-\n"), "empty reply"; print(t)' > "$OUT/$tag-$k-$r.txt"
  done
  kill $pid; wait $pid || true
}
"$LOCK" loop-v1-restore -- zsh -c "$(typeset -f body serve_run); PY=$PY SUSHI=$SUSHI OUT=$OUT PORT=$PORT; common=(${(j: :)${(@q)common}}); serve_run warm A B B"
"$LOCK" loop-v1-cold -- zsh -c "$(typeset -f body serve_run); PY=$PY SUSHI=$SUSHI OUT=$OUT PORT=$PORT; common=(${(j: :)${(@q)common}}); serve_run cold B"
echo "[v1] KLD (want 0 everywhere):"
for f in "$OUT"/T1-*.json "$OUT"/zeroT*-*.json; do echo "  ${f:t}: $("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print({k: d[k] for k in d if "kld" in k or "top1" in k or "match" in k})' "$f")"; done
grep -h "\[cache\]" "$OUT"/serve-warm.log | tail -3 || true
if [ -s "$OUT/cold-1-B.txt" ] && [ "$(wc -c < "$OUT/cold-1-B.txt")" -gt 20 ] && \
   cmp -s "$OUT/warm-2-B.txt" "$OUT/warm-3-B.txt" && cmp -s "$OUT/warm-3-B.txt" "$OUT/cold-1-B.txt"; then
  echo "[v1] restore: PASS (restored B == first B == cold B)"
else
  echo "[v1] restore: FAIL"; diff "$OUT/warm-3-B.txt" "$OUT/cold-1-B.txt" | head -20
fi
